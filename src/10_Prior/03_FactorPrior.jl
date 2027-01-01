"""
$(DocStringExtensions.TYPEDEF)

Factor-based prior estimator for asset returns.

`FactorPrior` is a low order prior estimator that computes the mean and covariance of asset returns from a factor model. `pe` fits the factor moments on the factor returns, and `re` fits the loadings of each asset on the factors. The estimator projects the factor moments through the loadings, and processes the covariance with `mp`. When `rsd` is `true`, it adds to the covariance the residual variances that `ve` measures.

The covariance is the plug-in estimator of the factor model that [fan2008](@citet) state. It is the loadings times the factor covariance times the transposed loadings, plus the diagonal matrix of the residual variances. The library differs from the source in three ways:

  - The mean adds the regression intercepts. The model of the source has no intercepts.
  - The default `re` is stepwise, so an asset can drop a factor. The source fits every factor by least squares.
  - `ve` sizes the residual variances. The default [`SimpleVariance`](@ref) divides by `T - 1`, and the source divides by `T`.

# Fields

$(DocStringExtensions.FIELDS)

# Constructors

    FactorPrior(;
        pe::AbstractLowOrderPriorEstimator_Asset_AssetFactor = EmpiricalPrior(),
        mp::AbstractMatrixProcessingEstimator = MatrixProcessing(),
        re::AbstractTimeSeriesRegressionEstimator = StepwiseRegression(),
        ve::StatsBase.CovarianceEstimator = SimpleVariance(),
        rsd::Bool = true,
        mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot(),
        horizon_lift::AbstractHorizonLift = CompoundedHorizonLift(),
        cache::Option{<:AbstractPartialFitState} = nothing,
        x_src::Option{<:AbstractReturnsSource} = nothing
    ) -> FactorPrior

Keywords correspond to the struct's fields.

## Validation

  - No moment estimator or regression that the prior holds has a [`FoldOnStep`](@ref) in its tree, see [`assert_fold_rule_place`](@ref). An `ArgumentError` is thrown otherwise.
  - `x_src` is `nothing`, `DataSource()` or `ExcessSource()`, see [`assert_returns_source`](@ref).
  - The `x_src` of `pe`, `re` is `nothing`, because the prior picks the returns that it reads, see [`assert_inner_reader`](@ref).
  - When `rsd` is `true`, `mp` states the estimator that repairs the covariance, see [`assert_matrix_processing_posdef`](@ref).

## Propagated parameters

[`factory`](@ref) passes its arguments on to these `@fprop` fields:

  - `pe`: Recursively updated through [`factory`](@ref).
  - `re`: Recursively updated through [`factory`](@ref).
  - `ve`: Recursively updated through [`factory`](@ref).
  - `cache`: Carried unchanged through [`factory`](@ref).

## View parameters

[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:

  - `re`: Recursively viewed through [`port_opt_view`](@ref).
  - `ve`: Recursively viewed through [`port_opt_view`](@ref).
  - `cache`: Sliced to the selected assets through [`port_opt_view`](@ref).

## The incremental fit

This prior has no exact incremental recursion, so the online step refits from a sample buffer. [`Online`](@ref) seeds `cache`, and [`partial_fit!`](@ref) appends each observation to it. The one-argument [`prior`](@ref) runs the batch verb of this estimator over the rows in the buffer. The answer equals a batch fit over those rows, and a `max_history` on the wrapper cuts the whole fit.

[`obs_weights_view`](@ref) drops `cache`, because a partial-fit state has no slice on the observation axis. [`show_fields`](@ref) does not render it, because a running buffer is not part of the configuration.

## Composition: what this estimator forwards

This estimator lifts a factor-axis prior onto the asset axis. It rebuilds `X` as `F * transpose(M) .+ transpose(b)`, so it builds its prior result itself and does not forward one along its own axis. The forwarding rule still governs each field. This estimator does not change the factor distribution. [`FactorBlackLittermanPrior`](@ref) is this estimator with views on the factor block before the lift.

  - The factor block `f_pr` is the result of the wrapped factor prior, forwarded whole. It needs no reconstruction, because the asset moments are its projection and not an update of it.
  - `mu` and `sigma` are that block projected through the loadings, so `mu == rr.M * f_pr.mu + rr.b` holds for every investable asset when `horizon` is `nothing`. When `rsd` is `true`, `sigma` also holds the residual variances.
  - `chol` is not forwarded. The lift rebuilds it on the asset axis from `M * matrix_square_root(mtx_sqrt, f_pr.sigma)`, and adds the residual block when `rsd` is `true`. It factorises `sigma` before matrix processing, see [`factor_lift`](@ref). An `mp` that denoises or detones moves `sigma` and leaves `chol` as it was.
  - `horizon` is the horizon of the factor prior. The regression and the residual variances describe one period, so `horizon_lift` states how the lift reaches that horizon.
  - `w` is the observation weights of the factor prior. This estimator wraps only a factor prior, and `posterior_X` has the rows of `F`, so these are the only weights, and they are on the correct axis. The `ens`, `kld` and `ow` of the factor prior come with them.

# Examples

```jldoctest
julia> FactorPrior()
FactorPrior
            pe ┼ EmpiricalPrior
               │           ce ┼ PortfolioOptimisersCovariance
               │              │   ce ┼ Covariance
               │              │      │          me ┼ SimpleExpectedReturns
               │              │      │             │   w ┴ nothing
               │              │      │          ce ┼ GeneralCovariance
               │              │      │             │   ce ┼ StatsBase.SimpleCovariance: StatsBase.SimpleCovariance(true)
               │              │      │             │    w ┴ nothing
               │              │      │   deviation ┼ FullDeviation()
               │              │      │           w ┴ nothing
               │              │   mp ┼ MatrixProcessing
               │              │      │      pdm ┼ PositiveDefinite
               │              │      │          │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
               │              │      │          │   kwargs ┴ @NamedTuple{}: NamedTuple()
               │              │      │       dn ┼ nothing
               │              │      │       dt ┼ nothing
               │              │      │   custom ┼ nothing
               │              │      │    order ┴ NTuple{4, Symbol}: (:pdm, :dn, :dt, :custom)
               │           me ┼ SimpleExpectedReturns
               │              │   w ┴ nothing
               │      horizon ┼ nothing
               │   fill_limit ┼ nothing
               │        x_src ┴ nothing
            mp ┼ MatrixProcessing
               │      pdm ┼ PositiveDefinite
               │          │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
               │          │   kwargs ┴ @NamedTuple{}: NamedTuple()
               │       dn ┼ nothing
               │       dt ┼ nothing
               │   custom ┼ nothing
               │    order ┴ NTuple{4, Symbol}: (:pdm, :dn, :dt, :custom)
            re ┼ StepwiseRegression
               │        crit ┼ PValue
               │             │   alpha ┴ Float64: 0.05
               │   direction ┼ ForwardSelection()
               │      target ┼ LinearModel
               │             │   kwargs ┴ @NamedTuple{}: NamedTuple()
               │      choice ┼ BatchChoice()
               │    included ┼ nothing
               │       x_src ┴ nothing
            ve ┼ SimpleVariance
               │          me ┼ SimpleExpectedReturns
               │             │   w ┴ nothing
               │           w ┼ nothing
               │   corrected ┴ Bool: true
           rsd ┼ Bool: true
      mtx_sqrt ┼ EigenFallbackSquareRoot()
  horizon_lift ┼ CompoundedHorizonLift()
         x_src ┴ nothing
```

# Related

  - [`AbstractLowOrderPriorEstimator_Factor`](@ref)
  - [`AbstractLowOrderPriorEstimator_Asset_AssetFactor`](@ref)
  - [`AbstractMatrixProcessingEstimator`](@ref)
  - [`AbstractTimeSeriesRegressionEstimator`](@ref)
  - [`AbstractVarianceEstimator`](@ref)
  - [`library_covariance_estimator`](@ref)
  - [`EmpiricalPrior`](@ref)
  - [`StepwiseRegression`](@ref)
  - [`SimpleVariance`](@ref)
  - [`prior`](@ref)
  - [`factory`](@ref)
  - [`port_opt_view`](@ref)

# References

  - $(ref_dict[:fan2008]) Section 1.2, Equations 1.3 and 1.4. $(ref_dict[:no_original_source])
"""
@propagatable @concrete struct FactorPrior <: AbstractLowOrderPriorEstimator_Factor
    """
    $(field_dict[:pe])
    """
    @fprop pe
    """
    $(field_dict[:mp])
    """
    mp
    """
    $(field_dict[:re])
    """
    @fprop @vprop re
    """
    $(field_dict[:ve_slot])
    """
    @fprop @vprop ve
    """
    $(field_dict[:rsd])
    """
    rsd
    """
    $(field_dict[:mtx_sqrt])
    """
    mtx_sqrt
    """
    $(field_dict[:horizon_lift])
    """
    horizon_lift
    """
    $(field_dict[:pfcache])
    """
    @fprop @vprop cache
    """
    $(field_dict[:x_src_pe])
    """
    x_src
    function FactorPrior(pe::AbstractLowOrderPriorEstimator_Asset_AssetFactor,
                         mp::AbstractMatrixProcessingEstimator,
                         re::AbstractTimeSeriesRegressionEstimator,
                         ve::StatsBase.CovarianceEstimator, rsd::Bool,
                         mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm},
                         horizon_lift::AbstractHorizonLift,
                         cache::Option{<:AbstractPartialFitState},
                         x_src::Option{<:AbstractReturnsSource})
        assert_returns_source(x_src, DATA_RETURNS_SOURCES, :FactorPrior)
        assert_inner_reader(pe, :pe, :FactorPrior)
        assert_inner_reader(re, :re, :FactorPrior)
        assert_fold_rule_place(re, :re, "FactorPrior")
        assert_fold_rule_place(ve, :ve, "FactorPrior")
        if rsd
            assert_matrix_processing_posdef(mp)
        end
        return new{typeof(pe), typeof(mp), typeof(re), typeof(ve), typeof(rsd),
                   typeof(mtx_sqrt), typeof(horizon_lift), typeof(cache), typeof(x_src)}(pe,
                                                                                         mp,
                                                                                         re,
                                                                                         ve,
                                                                                         rsd,
                                                                                         mtx_sqrt,
                                                                                         horizon_lift,
                                                                                         cache,
                                                                                         x_src)
    end
end
function FactorPrior(;
                     pe::AbstractLowOrderPriorEstimator_Asset_AssetFactor = EmpiricalPrior(),
                     mp::AbstractMatrixProcessingEstimator = MatrixProcessing(),
                     re::AbstractTimeSeriesRegressionEstimator = StepwiseRegression(),
                     ve::StatsBase.CovarianceEstimator = SimpleVariance(), rsd::Bool = true,
                     mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot(),
                     horizon_lift::AbstractHorizonLift = CompoundedHorizonLift(),
                     cache::Option{<:AbstractPartialFitState} = nothing,
                     x_src::Option{<:AbstractReturnsSource} = nothing)::FactorPrior
    return FactorPrior(pe, mp, re, ve, rsd, mtx_sqrt, horizon_lift, cache, x_src)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Renders every field of a [`FactorPrior`](@ref) except `cache`.

The state in `cache` belongs to an incremental fit and is not part of the configuration, and it would print under the estimator at every site that renders one. Set `set_show_nothing_fields!(:FactorPrior, true)` to render it.

# Arguments

  - `::FactorPrior`: Prior estimator, read for its type alone.

# Returns

  - `fields::Tuple`: The field names to render, which is `(:pe, :mp, :re, :ve, :rsd, :mtx_sqrt, :horizon_lift, :x_src)`.

# Related

  - [`FactorPrior`](@ref)
  - [`show_fields`](@ref)
  - [`set_show_nothing_fields!`](@ref)
"""
show_fields(::FactorPrior) = (:pe, :mp, :re, :ve, :rsd, :mtx_sqrt, :horizon_lift, :x_src)
# Expose `:me` and `:ce` from the embedded asset prior estimator `pe` for transparent access
# (see [`@forward_properties`](@ref)).
@forward_properties FactorPrior begin
    forward(pe, me, ce)
end
"""
    factor_reconstruction(re::AbstractTimeSeriesRegressionEstimator, X::MatNum,
                          F::MatNum) -> Tuple{AbstractLoadingsRegressionResult, MatNum}

Fit the loadings and rebuild the asset returns from the factor returns.

This is the first half of the factor lift, and the only half that every factor-axis estimator uses. It fits `re` on `(X, F)`, and returns the regression result and the posterior returns matrix `F * transpose(M) .+ transpose(b)`. [`FactorPrior`](@ref), [`FactorBlackLittermanPrior`](@ref) and [`AugmentedBlackLittermanPrior`](@ref) each write this matrix into `LowOrderPrior.X`.

[`factor_lift`](@ref) is the second half, which projects the factor moments through the loadings. The two halves are separate functions because [`FactorBlackLittermanPrior`](@ref) needs the reconstruction before it has the moments to project. Its views change the factor distribution, so its factor moments exist only after the Black-Litterman update.

# Algorithm

 1. Fit `re` on `(X, F)` with [`regression`](@ref) to get `rr`. `rr.M` holds the ``N \\times K`` loadings, and `rr.b` holds the ``N \\times 1`` intercepts.
 2. Rebuild the asset returns as `F * transpose(rr.M) .+ transpose(rr.b)` to get `posterior_X`. It has the rows of `F` and the columns of `X`.

# Arguments

  - $(arg_dict[:re])
  - $(arg_dict[:X])
  - $(arg_dict[:F])

# Returns

  - `rr::AbstractLoadingsRegressionResult`: Regression result carrying the loadings `M` and intercepts `b`.
  - `posterior_X::MatNum`: Reconstructed asset returns, `observations × assets`.

# Related

  - [`factor_lift`](@ref)
  - [`factor_determined_fit`](@ref)
  - [`regression`](@ref)
  - [`FactorPrior`](@ref)
  - [`LowOrderPrior`](@ref)
"""
function factor_reconstruction(re::AbstractTimeSeriesRegressionEstimator, X::MatNum,
                               F::MatNum)
    rr = regression(re, X, F)
    return rr, F * transpose(rr.M) .+ transpose(rr.b)
end
"""
    factor_no_asset_prior(f_prior::AbstractPriorResult, X::MatNum) -> LowOrderPrior

Return the `NaN` estimate of a factor-axis prior whose factor prior prices no factor.

[`FactorPrior`](@ref) and [`FactorBlackLittermanPrior`](@ref) call it when [`prices_no_asset`](@ref) holds for their factor prior. Such a factor prior determines no asset. A factor prior in its warm-up is one. A factor prior over a window of one row is another, because a covariance over one row is `NaN`. A regression with an intercept has no fit over one row, so the prior fits no regression. [`AugmentedBlackLittermanPrior`](@ref) gives the `NaN` estimate in the same case.

The two priors also call it when their regression or their residual variances raise a [`SingularFitError`](@ref). Observation weights with no entry above zero over the window are one cause. No earlier fit states that cause. [`factor_determined_fit`](@ref) warns for the regression, and [`factor_lift`](@ref) for the residual variances. Each warns with [`warn_no_asset_prior`](@ref) and returns `nothing`.

# Arguments

  - `f_prior`: The result of the factor prior.
  - `X`: Asset returns matrix, oriented and not reduced (observations × assets).

# Returns

  - `pr::LowOrderPrior`: The result of [`no_asset_prior`](@ref) over the rows of `X` that `f_prior.X` carries, which [`scenario_window`](@ref) cuts. Its `o_X` is `nothing`, because `X` is the returns themselves. It holds the `w`, `ens`, `eoc`, `kld`, `ow` and `horizon` of `f_prior`. It holds no factor block: the factor block of a prior result pairs `rr` with `f_pr`, and the window has no regression. A solve of [`optimise`](@ref) over it fails, and its fallback chain runs.

# Related

  - [`prices_no_asset`](@ref)
  - [`no_asset_prior`](@ref)
  - [`warn_no_asset_prior`](@ref)
  - [`FactorPrior`](@ref)
  - [`FactorBlackLittermanPrior`](@ref)
"""
function factor_no_asset_prior(f_prior::AbstractPriorResult, X::MatNum)
    Xn = scenario_window(size(f_prior.X, 1), X)
    return no_asset_prior(Xn; w = f_prior.w, ens = f_prior.ens, eoc = f_prior.eoc,
                          kld = f_prior.kld, ow = f_prior.ow, horizon = f_prior.horizon)
end
"""
    coverage_regression(re::AbstractTimeSeriesRegressionEstimator, cmsk::Nothing)
    coverage_regression(re::AbstractTimeSeriesRegressionEstimator, cmsk::BitVector)

Takes the view of a regression estimator at the assets that a factor prior fits.

[`FactorPrior`](@ref), [`FactorBlackLittermanPrior`](@ref) and [`AugmentedBlackLittermanPrior`](@ref) fit the regression on the columns of the returns that a mask keeps. A regression can hold one value per asset, such as the factor set of each asset in `included` of a [`StepwiseRegression`](@ref). That value must describe the same columns as the returns that the fit reads, so the prior takes the view of the regression with the same mask.

# Algorithm

The method that Julia selects is the algorithm.

 1. If `cmsk` is `nothing`, every asset is in the fit, so return `re`.
 2. If `cmsk` is a mask, return [`port_opt_view`](@ref) of `re` at `findall(cmsk)`.

# Arguments

  - $(arg_dict[:re])
  - `cmsk`: The mask of the assets in the fit, or `nothing`.

# Returns

  - `re::AbstractTimeSeriesRegressionEstimator`: The regression on the assets in the fit.

# Related

  - [`factor_reconstruction`](@ref)
  - [`coverage_reduction`](@ref)
  - [`port_opt_view`](@ref)
"""
function coverage_regression(re::AbstractTimeSeriesRegressionEstimator, ::Nothing)
    return re
end
function coverage_regression(re::AbstractTimeSeriesRegressionEstimator, cmsk::BitVector)
    return port_opt_view(re, findall(cmsk))
end
"""
$(DocStringExtensions.TYPEDEF)

The asset moments that a factor lift projects from the factor moments, with the residual variances that it measured.

This type is an implementation detail and is not intended for direct use. [`factor_lift`](@ref) makes it. [`FactorPrior`](@ref) and [`FactorBlackLittermanPrior`](@ref) read it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`factor_lift`](@ref)
  - [`FactorPrior`](@ref)
  - [`FactorBlackLittermanPrior`](@ref)
"""
@concrete struct LiftedFactorMoments
    """
    `mu`: The asset expected returns.
    """
    mu
    """
    `sigma`: The asset covariance matrix.
    """
    sigma
    """
    `chol`: The square-root factor, whose trailing block is the residual standard deviations when the lift adds a residual block.
    """
    chol
    """
    `esigma`: The residual variances, or `nothing` when the lift adds no residual block.
    """
    esigma
    """
    `edof`: The degrees of freedom of the residual variances, or `nothing` when none is known.
    """
    edof
    """
    `ediv`: The divisor of the residual variances, or `nothing` when the variance estimator states none.
    """
    ediv
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the factors whose moments a factor prior states.

A factor is ready when its mean and its variance are finite. This is the rule of the Investable Mask of a [`LowOrderPrior`](@ref), read over the factors. A factor prior can state `NaN` for one factor and finite moments for the others. A prior that lifts factor moments then reads the moments of the ready factors alone. [`FactorPrior`](@ref), [`FactorBlackLittermanPrior`](@ref), [`AugmentedBlackLittermanPrior`](@ref) and [`CrossSectionalFactorPrior`](@ref) read this mask.

The covariance of two ready factors must be finite, or the block of the ready factors states no covariance matrix. A factor prior that is a [`LowOrderPrior`](@ref) already keeps that rule. The check thus fails only on moments that a processing step or a direct call gives.

# Mathematical definition

```math
\\begin{align}
\\mathcal{R} &= \\left\\{k : \\hat{\\mu}_{f,k} \\in \\mathbb{R},\\ \\hat{\\Sigma}_{f,kk} \\in \\mathbb{R}\\right\\}\\,.
\\end{align}
```

Where:

  - ``\\mathcal{R}``: The ready factors.
  - ``\\hat{\\mu}_{f,k}``: Entry ``k`` of the factor mean that the factor prior states.
  - ``\\hat{\\Sigma}_{f,kl}``: Entry ``(k, l)`` of the factor covariance that the factor prior states.

# Arguments

  - `mu`: The factor means the factor prior stated.
  - `sigma`: The factor covariance the factor prior stated.

# Validation

  - `mu` and `sigma` agree on the factor axis. Raises a `DimensionMismatch`.
  - Every entry of `sigma` between two ready factors is finite. Raises an [`IsNonFiniteError`](@ref) that names the first such pair.

# Returns

  - `rdy::BitVector`: `true` at each ready factor.

# Related

  - [`determined_asset_mask`](@ref)
  - [`factor_lift`](@ref)
  - [`cross_sectional_factor_moments`](@ref)
  - [`cross_sectional_lift`](@ref)
"""
function ready_factor_mask(mu::VecNum, sigma::MatNum)::BitVector
    @argcheck(length(mu) == size(sigma, 1) == size(sigma, 2),
              DimensionMismatch("mu ($(length(mu))) and sigma ($(size(sigma))) must agree on the factor axis"))
    rdy = BitVector(map(k -> isfinite(mu[k]) && isfinite(sigma[k, k]), eachindex(mu)))
    if all(rdy)
        # Every factor is ready, so the check below reads every entry. A factor prior with
        # no gap pays one pass over the covariance and no temporary matrix.
        c = findfirst(!isfinite, sigma)
    else
        c = findfirst(.!isfinite.(sigma) .& rdy .& transpose(rdy))
    end
    @argcheck(isnothing(c),
              IsNonFiniteError("the factor prior states a finite mean and a finite variance for factors $(c[1]) and $(c[2]), and a covariance between them of $(sigma[c]), so the block of the factors whose moments it states is not a covariance matrix. Give pe a factor prior whose covariance is finite wherever both factors have a finite mean and a finite variance."))
    return rdy
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Return the assets whose moments the factor moments determine.

The mean of an asset reads the factor means only on the support of its loadings, the factors where its loading is not zero. Its covariance with another asset reads the factor covariance only on the two supports. An asset is determined when its loadings are finite and its support holds only ready factors. A factor that is not ready changes no moment of an asset with a zero loading on it. A regression that selects factors, such as a [`StepwiseRegression`](@ref), gives such zero loadings.

# Mathematical definition

```math
\\begin{align}
\\mathcal{D} &= \\left\\{i : B_{ik} \\in \\mathbb{R} \\ \\forall k,\\ k \\in \\mathcal{R} \\ \\forall k : B_{ik} \\neq 0\\right\\}\\,.
\\end{align}
```

Where:

  - ``\\mathcal{D}``: The determined assets.
  - ``\\mathcal{R}``: The ready factors, from [`ready_factor_mask`](@ref).
  - ``B_{ik}``: The loading of asset ``i`` on factor ``k``, entry ``(i, k)`` of `L`.

# Arguments

  - `L`: The loadings, `assets × factors`.
  - `rdy`: `true` at each ready factor.

# Validation

  - `L` and `rdy` agree on the factor axis. Raises a `DimensionMismatch`.

# Returns

  - `det::BitVector`: `true` at each determined asset.

# Related

  - [`ready_factor_mask`](@ref)
  - [`factor_determined_view`](@ref)
  - [`cross_sectional_investable`](@ref)
  - [`cross_sectional_no_asset_prior`](@ref)
"""
function determined_asset_mask(L::MatNum, rdy::AbstractVector{Bool})::BitVector
    @argcheck(size(L, 2) == length(rdy),
              DimensionMismatch("L ($(size(L, 2)) columns) and rdy ($(length(rdy))) must agree on the factor axis"))
    return vec(all(isfinite.(L) .& (transpose(rdy) .| iszero.(L)); dims = 2))
end
"""
    ready_factor_view(pr::AbstractPriorResult)
        -> Tuple{BitVector, Option{BitVector}, AbstractPriorResult}

View a factor prior result at the factors whose moments it states.

[`FactorBlackLittermanPrior`](@ref), [`BayesianBlackLittermanPrior`](@ref) and [`AugmentedBlackLittermanPrior`](@ref) update a factor distribution. Each update runs over the ready factors alone, see [`ready_factor_mask`](@ref), and writes `NaN` back at the other factors.

# Algorithm

 1. Take the ready factors `rdy` of `pr.mu` and `pr.sigma` with [`ready_factor_mask`](@ref).
 2. Let `fmsk` be `nothing` when every factor is ready, and `rdy` otherwise.
 3. View `pr` at `fmsk` with [`investable_prior`](@ref). A mask of `nothing` returns `pr` itself.

# Arguments

  - $(arg_dict[:pr])

# Validation

  - The rules of [`ready_factor_mask`](@ref).

# Returns

  - `rdy::BitVector`: `true` at each ready factor.
  - `fmsk::Option{BitVector}`: `rdy`, or `nothing` when every factor is ready.
  - `rpr::AbstractPriorResult`: The view of `pr` at the ready factors.

# Related

  - [`ready_factor_mask`](@ref)
  - [`bl_ready_preroll`](@ref)
  - [`investable_prior`](@ref)
"""
function ready_factor_view(pr::AbstractPriorResult)
    rdy = ready_factor_mask(pr.mu, pr.sigma)
    fmsk = all(rdy) ? nothing : rdy
    return rdy, fmsk, investable_prior(fmsk, pr)
end
"""
    factor_determined_view(rr::Regression, Xc::MatNum, posterior_X::MatNum,
                           cmsk::Option{BitVector}, f_mu::VecNum, f_sigma::MatNum)
        -> Option{Tuple}

Take the view of a factor fit at the assets whose moments the factor moments determine.

[`FactorPrior`](@ref) and [`FactorBlackLittermanPrior`](@ref) call it after the regression and before the lift, through [`factor_determined_fit`](@ref). A factor prior can state `NaN` for some factors and finite moments for the others. An asset that loads on such a factor has no moment, see [`determined_asset_mask`](@ref). The prior gives `NaN` for it, as for an asset outside the Coverage Universe. The other assets read the ready factors alone, and [`factor_lift`](@ref) lifts their moments. [`AugmentedBlackLittermanPrior`](@ref) calls it after its regression too, and puts the determined assets into its joint system in place of a lift.

# Algorithm

 1. Take the ready factors with [`ready_factor_mask`](@ref). When every factor is ready, return the arguments unchanged.
 2. Take the determined assets with [`determined_asset_mask`](@ref) on `rr.M`. When no asset is determined, return `nothing`. When every asset is determined, return the arguments unchanged.
 3. Write the determined assets into the positions of `cmsk` that are `true`, or take them as the mask when `cmsk` is `nothing`.
 4. Return the view of `rr` at the determined assets with [`port_opt_view`](@ref). Return also the columns of `Xc` and `posterior_X` at those assets, and the mask of step 3.

# Arguments

  - `rr`: The regression result of the assets of `Xc`.
  - `Xc`: The asset returns of the Coverage Universe (observations × assets).
  - `posterior_X`: The reconstructed returns of the same assets.
  - `cmsk`: The mask of the Coverage Universe on the full asset axis, or `nothing` when it holds every asset.
  - `f_mu`: The factor means that the lift reads.
  - `f_sigma`: The factor covariance that the lift reads.

# Validation

  - The rules of [`ready_factor_mask`](@ref) and [`determined_asset_mask`](@ref).

# Returns

  - `fd::Option{Tuple}`: `nothing` when no asset is determined. Otherwise the tuple `(rr, Xc, posterior_X, cmsk)` at the determined assets. Here `cmsk` is the mask of those assets on the full asset axis, or `nothing` when it holds every asset.

# Related

  - [`ready_factor_mask`](@ref)
  - [`determined_asset_mask`](@ref)
  - [`factor_lift`](@ref)
  - [`factor_no_asset_prior`](@ref)
  - [`coverage_reduction`](@ref)
"""
function factor_determined_view(rr::Regression, Xc::MatNum, posterior_X::MatNum,
                                cmsk::Option{BitVector}, f_mu::VecNum, f_sigma::MatNum)
    rdy = ready_factor_mask(f_mu, f_sigma)
    if all(rdy)
        return rr, Xc, posterior_X, cmsk
    end
    det = determined_asset_mask(rr.M, rdy)
    if !any(det)
        return nothing
    end
    if all(det)
        return rr, Xc, posterior_X, cmsk
    end
    msk = isnothing(cmsk) ? det : copy(cmsk)
    if !isnothing(cmsk)
        msk[cmsk] = det
    end
    idx = findall(det)
    return port_opt_view(rr, idx), Xc[:, idx], posterior_X[:, idx], msk
end
"""
    factor_determined_fit(re::AbstractTimeSeriesRegressionEstimator, Xc::MatNum, F::MatNum,
                          cmsk::Option{BitVector}, f_mu::VecNum, f_sigma::MatNum,
                          name::AbstractString, id) -> Option{Tuple}

Fit the loadings of a factor fit, and take its view at the assets that the factor moments determine.

[`FactorPrior`](@ref), [`FactorBlackLittermanPrior`](@ref) and [`AugmentedBlackLittermanPrior`](@ref) call it before they read the loadings. A regression can fail to fit the values of the window. Observation weights with no entry above zero over the window are one cause, see [`fit_observation_weights`](@ref). The regression then raises a [`SingularFitError`](@ref), and no row limit states that cause before the fit. The function warns with the cause and returns `nothing`, as when it determines no asset. The prior then gives its `NaN` estimate, and a solve over it falls back.

# Algorithm

 1. Take the view of `re` at `cmsk` with [`coverage_regression`](@ref). Fit the loadings and rebuild the asset returns with [`factor_reconstruction`](@ref) to get `rr` and `posterior_X`.
 2. When step 1 raises a [`SingularFitError`](@ref), warn with [`warn_no_asset_prior`](@ref) under `name` and `id`, and return `nothing`. Rethrow every other error.
 3. Return [`factor_determined_view`](@ref) of `rr`, `Xc`, `posterior_X`, `cmsk`, `f_mu` and `f_sigma`.

# Arguments

  - $(arg_dict[:re])
  - `Xc`: The asset returns of the Coverage Universe (observations × assets).
  - $(arg_dict[:F])
  - `cmsk`: The mask of the Coverage Universe on the full asset axis, or `nothing` when it holds every asset.
  - `f_mu`: The factor means that the prior reads.
  - `f_sigma`: The factor covariance that the prior reads.
  - `name`: The name of the prior, which starts the warning.
  - `id`: The identifier of the caller, from `@log_id()`.

# Returns

  - `fd::Option{Tuple}`: `nothing` when the regression cannot fit the window or no asset is determined. Otherwise the tuple of [`factor_determined_view`](@ref).

# Related

  - [`factor_reconstruction`](@ref)
  - [`factor_determined_view`](@ref)
  - [`coverage_regression`](@ref)
  - [`warn_no_asset_prior`](@ref)
  - [`factor_no_asset_prior`](@ref)
"""
function factor_determined_fit(re::AbstractTimeSeriesRegressionEstimator, Xc::MatNum,
                               F::MatNum, cmsk::Option{BitVector}, f_mu::VecNum,
                               f_sigma::MatNum, name::AbstractString, id)
    rr, posterior_X = try
        factor_reconstruction(coverage_regression(re, cmsk), Xc, F)
    catch err
        if !(isa(err, SingularFitError))
            rethrow()
        end
        warn_no_asset_prior(name, err.msg, id)
        return nothing
    end
    return factor_determined_view(rr, Xc, posterior_X, cmsk, f_mu, f_sigma)
end
"""
    factor_lift(mp::AbstractMatrixProcessingEstimator, ve::StatsBase.CovarianceEstimator,
                rsd::Bool, rr::AbstractLoadingsRegressionResult, f_mu::VecNum, f_sigma::MatNum,
                X::MatNum, posterior_X::MatNum, name::AbstractString, id,
                T::Real = size(posterior_X, 1);
                mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot(),
                horizon_lift::AbstractHorizonLift = CompoundedHorizonLift(),
                horizon::Option{<:Number} = nothing, kwargs...)
        -> Option{LiftedFactorMoments}

Project factor moments onto the asset axis through the regression loadings.

This is the second half of the factor lift, and [`FactorPrior`](@ref) and [`FactorBlackLittermanPrior`](@ref) both call it. It maps `f_mu` and `f_sigma` through the loadings and processes the covariance. When `rsd` is `true`, it adds the diagonal residual block to the covariance and to the square-root factor.

The residual variances read the observation weights of `ve`. They can fail to fit the values of the window. Observation weights with no entry above zero over the window are one cause, see [`fit_observation_weights`](@ref). The variances then raise a [`SingularFitError`](@ref). The function warns with the cause and returns `nothing`, as [`factor_determined_fit`](@ref) does for the regression. Each caller then gives its `NaN` estimate, see [`factor_no_asset_prior`](@ref).

The two callers differ only in the factor moments that they pass. [`FactorPrior`](@ref) passes the moments of the wrapped prior, and [`FactorBlackLittermanPrior`](@ref) passes the Black-Litterman posterior moments.

# Mathematical definition

```math
\\begin{align}
\\hat{\\boldsymbol{\\mu}} &= \\mathbf{B} \\hat{\\boldsymbol{f}} + \\boldsymbol{\\alpha}\\,, \\\\
\\hat{\\mathbf{\\Sigma}} &= \\mathbf{B} \\mathbf{\\Sigma}_f \\mathbf{B}^\\intercal + \\mathbf{\\Sigma}_\\varepsilon\\,.
\\end{align}
```

Where:

  - ``\\hat{\\boldsymbol{\\mu}}``: ``N \\times 1`` asset expected returns vector.
  - ``\\hat{\\mathbf{\\Sigma}}``: ``N \\times N`` asset covariance matrix.
  - ``\\mathbf{B}``: ``N \\times K`` factor loadings matrix, `rr.M`.
  - ``\\boldsymbol{\\alpha}``: ``N \\times 1`` vector of regression intercepts, `rr.b`.
  - ``\\hat{\\boldsymbol{f}}``: ``K \\times 1`` factor expected returns vector, `f_mu`.
  - ``\\mathbf{\\Sigma}_f``: ``K \\times K`` factor covariance matrix, `f_sigma`.
  - ``\\mathbf{\\Sigma}_\\varepsilon``: ``N \\times N`` diagonal matrix of residual variances, present only when `rsd` is `true`.

The returned `chol` is the transpose of ``[\\mathbf{B} \\mathbf{L}_f \\quad \\mathbf{\\Sigma}_\\varepsilon^{1/2}]``, where ``\\mathbf{L}_f`` is the square root of ``\\mathbf{\\Sigma}_f`` that [`matrix_square_root`](@ref) takes under `mtx_sqrt`. By default it is the lower Cholesky factor of a positive definite matrix, and the eigen square root of a singular one. `chol` is ``(K + N) \\times N`` when `rsd` is `true`, and ``K \\times N`` when `rsd` is `false`. With `rsd = false`, neither `chol` nor ``\\hat{\\mathbf{\\Sigma}}`` holds the residual block.

The identity ``\\mathtt{chol}^\\intercal \\mathtt{chol} = \\hat{\\mathbf{\\Sigma}}`` holds before matrix processing only. The lift builds `chol` from the `f_sigma` that the caller passed, so step 4 of the algorithm changes `sigma` and does not change `chol`. The default [`MatrixProcessing`](@ref) leaves the projected covariance as it is, because its `pdm` changes nothing on a positive semi-definite matrix. Under that `mp` the identity holds on the returned pair. An `mp` that denoises or detones moves `sigma` and leaves `chol` as it was, so the identity then holds against the unprocessed covariance only. A consumer that needs a factor of the returned `sigma` must factorise it again.

The keyword `horizon` is the horizon of `f_mu` and `f_sigma`. The loadings, the intercepts and the residual variances describe one period. With `horizon = nothing` the factor moments describe one period too, and the two equations hold as they stand.

Otherwise `horizon_lift` states how the lift brings the parts to one horizon. Under [`CompoundedHorizonLift`](@ref), the function takes the one-period image of the factor moments, and applies the two equations over one period. It then compounds the asset moments to the horizon with [`compounded_lift`](@ref). Compounding is not linear, so `chol` is the square root of the returned `sigma`, `N × N`. The identity above then holds on the returned pair under every `mp`.

Under [`ScaledHorizonLift`](@ref), the function applies the two equations to the factor moments at the horizon, with the intercepts and the residual variances times the horizon. The returned `esigma` describes one period under both rules.

# Algorithm

 1. Read the loadings `M` and the intercepts `b` off `rr`. Take the factor moments to the period of the lift with [`one_period_exponent`](@ref), and the intercepts with [`lift_residual`](@ref). Both are the values as given when `horizon` is `nothing`.
 2. Take the ready factors of `f_mu` and `f_sigma` with [`ready_factor_mask`](@ref). Project the factor mean through the loadings to get `posterior_mu`. When a factor is not ready, take the product with [`support_product`](@ref), which reads the factor moments on the support of the loadings alone.
 3. Project the factor covariance through the loadings to get `posterior_sigma`, the systematic block, in the same way.
 4. Process `posterior_sigma` in place with [`sample_matrix_processing!`](@ref), under `mp`, `posterior_X` and `T`. The matrix is assembled from the factor moments, so the denoising step reads the count of the factor covariance, and not the number of rows of `posterior_X`.
 5. Take the square root of `f_sigma` under `mtx_sqrt` with [`factor_covariance_root`](@ref), and multiply it by the loadings to get `posterior_csigma`. When a factor is not ready, take the square root of the block of the ready factors. Write it into the same block of a zero matrix. This reads the `f_sigma` that the caller passed, which step 4 does not change. An indefinite `f_sigma` has no square root. When the square root or the factor moments of step 1 raise a [`SingularFitError`](@ref), warn with [`warn_no_asset_prior`](@ref) under `name` and `id`, and return `nothing`. The function takes the square root before steps 2 to 4, so it returns before their work.
 6. When `rsd` is `true`, take the reconstruction error `err = X - posterior_X`. Measure `esigma`, the column variances of `err`, with `ve`, through [`library_covariance_estimator`](@ref). Read the counts of those variances with [`variance_count`](@ref), and combine them with the `edof` of `rr` through [`residual_variance_counts`](@ref) to get `edof` and `ediv`. When this step raises a [`SingularFitError`](@ref), warn with [`warn_no_asset_prior`](@ref) under `name` and `id`, and return `nothing`. Rethrow every other error. Let `err_sigma` be the diagonal matrix of the variances that [`lift_residual`](@ref) gives. When `rsd` is `false`, `esigma` and `ediv` are `nothing`, and `edof` is the `edof` of `rr`.
 7. Under `rsd`, add `err_sigma` to `posterior_sigma`, and re-condition the sum with [`posdef!`](@ref) under the estimator that [`matrix_processing_posdef`](@ref) gives for `mp`. This is the only explicit [`posdef!`](@ref) call of the function. For a [`MatrixProcessing`](@ref) that estimator is `mp.pdm`, and it also acts on `posterior_sigma` inside step 4 when `:pdm` is a member of `mp.order`.
 8. Under `rsd`, append the columns of `sqrt.(err_sigma)` to `posterior_csigma`, so the factor also holds the block that step 7 added to the covariance.
 9. Take the moments to the horizon with [`compounded_lift`](@ref), under the exponent of [`horizon_exponent`](@ref). When the asset moments do not compound, or the compounded covariance has no square root, warn and return `nothing`, as in step 5. When `horizon` is `nothing`, this step changes nothing.
10. Reshape `posterior_csigma` to `length(posterior_mu)` columns and transpose it into `chol`. Return `mu`, `sigma`, `chol`, `esigma`, `edof` and `ediv`.

# Arguments

  - $(arg_dict[:mp])
  - $(arg_dict[:ve_slot])
  - $(arg_dict[:rsd])
  - `rr`: Regression result carrying the loadings `M` and intercepts `b`.
  - `f_mu`: Factor expected returns, `factors × 1`.
  - `f_sigma`: Factor covariance matrix, `factors × factors`.
  - $(arg_dict[:X])
  - `posterior_X`: Reconstructed asset returns from [`factor_reconstruction`](@ref).
  - `name`: The name of the prior, which starts the warning.
  - `id`: The identifier of the caller, from `@log_id()`.
  - `T`: The effective number of observations of `f_sigma`, which the denoising step of `mp` reads. A caller passes the count that the factor prior states, from [`moment_observation_count`](@ref). It is `size(posterior_X, 1)` by default.
  - $(arg_dict[:mtx_sqrt])
  - `horizon_lift`: The rule that brings the factor moments and the residual block to one horizon, an [`AbstractHorizonLift`](@ref).
  - `horizon`: The horizon of `f_mu` and `f_sigma`, or `nothing` when they describe one period.
  - `kwargs...`: Additional keyword arguments passed to matrix processing.

# Validation

  - The rules of [`ready_factor_mask`](@ref) on `f_mu` and `f_sigma`.
  - With a `horizon`, moments that break a rule of [`compounded_covariance`](@ref) under [`CompoundedHorizonLift`](@ref) are not refused. The function returns `nothing` with a warning that names the cause.
  - Each asset of `rr` loads on ready factors alone, as [`determined_asset_mask`](@ref) states, or its moments are `NaN`. [`factor_determined_view`](@ref) keeps these assets. The function does not check it.
  - Residual variances that cannot fit the values of the window are not refused. They raise a [`SingularFitError`](@ref), and the function returns `nothing` with a warning that names the cause.
  - A factor covariance with no square root under `mtx_sqrt` is not refused either. [`matrix_square_root`](@ref) raises a [`SingularFitError`](@ref), and the function returns `nothing` with a warning that names the smallest eigenvalue.

# Returns

  - `lift::Option{LiftedFactorMoments}`: `nothing` when the residual variances cannot fit the window, or when the factor covariance has no square root. With a `horizon`, it is also `nothing` when a factor moment has no one-period image, when an asset moment has no value at the horizon, or when the compounded covariance has no square root. Otherwise the asset expected returns, the asset covariance, its square-root factor, the residual variances, and their degrees of freedom and divisors. The trailing block of the factor holds the residual standard deviations when `rsd` is `true`. A factor that [`compounded_lift`](@ref) takes at the horizon has no such block. `esigma` and `ediv` are `nothing` when `rsd` is `false`, because the lift added no residual block. A caller writes the last three onto the loadings result that it returns. A consumer that needs the idiosyncratic variances, or their sampling law, then reads them off the block, and does not compute them again from the reconstruction error.

# Related

  - [`LiftedFactorMoments`](@ref)
  - [`factor_covariance_root`](@ref)
  - [`factor_reconstruction`](@ref)
  - [`factor_determined_fit`](@ref)
  - [`warn_no_asset_prior`](@ref)
  - [`factor_residual_config`](@ref)
  - [`Regression`](@ref)
  - [`FactorPrior`](@ref)
  - [`FactorBlackLittermanPrior`](@ref)
  - [`LowOrderPrior`](@ref)
"""
function factor_lift(mp::AbstractMatrixProcessingEstimator,
                     ve::StatsBase.CovarianceEstimator, rsd::Bool,
                     rr::AbstractLoadingsRegressionResult, f_mu::VecNum, f_sigma::MatNum,
                     X::MatNum, posterior_X::MatNum, name::AbstractString, id,
                     T::Real = size(posterior_X, 1);
                     mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm} = EigenFallbackSquareRoot(),
                     horizon_lift::AbstractHorizonLift = CompoundedHorizonLift(),
                     horizon::Option{<:Number} = nothing, kwargs...)
    M = rr.M
    # The regression states its intercepts and its residuals over one period, so factor
    # moments at a horizon meet them at one period, or meet them times the horizon (#3249).
    b = lift_residual(horizon_lift, horizon, rr.b)
    # Factor moments that do not compound to one period, or a factor covariance with no
    # square root, such as an indefinite one, give no lift, and the prior gives the `NaN`
    # estimate, as for its residual variances (#2739).
    (f_mu, f_sigma), rdy, Cf = try
        fm = compounded_moments(f_mu, f_sigma, one_period_exponent(horizon_lift, horizon))
        fr = ready_factor_mask(fm...)
        fm, fr, factor_covariance_root(mtx_sqrt, fm[2], fr)
    catch e
        if !(isa(e, SingularFitError))
            rethrow()
        end
        warn_no_asset_prior(name, e.msg, id)
        return nothing
    end
    if all(rdy)
        posterior_mu = M * f_mu + b
        posterior_sigma = M * f_sigma * transpose(M)
    else
        # A factor with no moment is `NaN`, and `0 * NaN` is `NaN`, so each product reads
        # the factor moments on the support of the loadings alone. The caller keeps the
        # assets that `determined_asset_mask` determines, so every product is finite
        # (#2598).
        posterior_mu = support_product(M, f_mu) + b
        posterior_sigma = support_product(M, f_sigma, M)
    end
    sample_matrix_processing!(mp, posterior_sigma, posterior_X, T; kwargs...)
    posterior_csigma = M * Cf
    esigma = nothing
    edof = rr.edof
    ediv = nothing
    if rsd
        err = X - posterior_X
        # The residual variances read the observation weights of `ve`. Variances that cannot
        # fit the values of the window, such as under weights with no entry above zero, give
        # no lift, and the prior gives the `NaN` estimate, as for its regression (#2709).
        try
            esigma = vec(Statistics.var(library_covariance_estimator(ve), err; dims = 1))
            (; edof, ediv) = residual_variance_counts(variance_count(ve, err), rr.edof,
                                                      size(err, 1))
        catch e
            if !(isa(e, SingularFitError))
                rethrow()
            end
            warn_no_asset_prior(name, e.msg, id)
            return nothing
        end
        err_sigma = LinearAlgebra.diagm(lift_residual(horizon_lift, horizon, esigma))
        posterior_sigma .+= err_sigma
        posdef!(matrix_processing_posdef(mp), posterior_sigma)
        posterior_csigma = hcat(posterior_csigma, sqrt.(err_sigma))
    end
    posterior_mu, posterior_sigma, posterior_csigma = try
        compounded_lift(horizon_exponent(horizon_lift, horizon), mp, mtx_sqrt, posterior_mu,
                        posterior_sigma, posterior_csigma)
    catch e
        if !(isa(e, SingularFitError))
            rethrow()
        end
        warn_no_asset_prior(name, e.msg, id)
        return nothing
    end
    return LiftedFactorMoments(posterior_mu, posterior_sigma,
                               transpose(reshape(posterior_csigma, length(posterior_mu), :)),
                               esigma, edof, ediv)
end
"""
    lifted_covariance(lift::Nothing) -> Nothing
    lifted_covariance(lift::LiftedFactorMoments) -> MatNum

Gives the covariance of a [`factor_lift`](@ref), for the field `one_period_sigma` of a prior result.

# Arguments

  - `lift`: The answer of the lift. It is `nothing` when the residual variances cannot fit the window.

# Returns

  - `sigma::Option{<:MatNum}`: The covariance of the assets, or `nothing`.

# Related

  - [`factor_lift`](@ref)
  - [`stated_one_period_covariance`](@ref)
"""
function lifted_covariance(::Nothing)
    return nothing
end
function lifted_covariance(lift::LiftedFactorMoments)
    return lift.sigma
end
"""
    factor_covariance_root(mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm},
                           f_sigma::MatNum, rdy::AbstractVector{Bool}) -> MatNum

Takes the square root of the factor covariance matrix that [`factor_lift`](@ref) projects through the loadings.

This function is an implementation detail and is not intended for direct use. When every factor is ready, the square root is that of `f_sigma`. Otherwise it is the square root of the block of the ready factors, written into the same block of a zero matrix. A factor with no moment is `NaN`, and the block keeps its `NaN` out of the product.

# Arguments

  - $(arg_dict[:mtx_sqrt])
  - `f_sigma`: Factor covariance matrix, `factors × factors`.
  - `rdy`: The ready factors, from [`ready_factor_mask`](@ref).

# Validation

  - The block of the ready factors has a square root under `mtx_sqrt`. Raises a [`SingularFitError`](@ref) from [`matrix_square_root`](@ref), which [`factor_lift`](@ref) catches.

# Returns

  - `Cf::MatNum`: The square root, `factors × factors`.

# Related

  - [`factor_lift`](@ref)
  - [`matrix_square_root`](@ref)
  - [`ready_factor_mask`](@ref)
"""
function factor_covariance_root(mtx_sqrt::Option{<:AbstractMatrixSquareRootAlgorithm},
                                f_sigma::MatNum, rdy::AbstractVector{Bool})
    if all(rdy)
        return matrix_square_root(mtx_sqrt, f_sigma)
    end
    Lf = matrix_square_root(mtx_sqrt, f_sigma[rdy, rdy])
    Cf = zeros(eltype(Lf), size(f_sigma))
    Cf[rdy, rdy] = Lf
    return Cf
end
"""
$(DocStringExtensions.TYPEDEF)

The degrees of freedom and the divisor of each residual variance that a lift measures.

This type is an implementation detail and is not intended for direct use. [`residual_variance_counts`](@ref) and [`cross_sectional_variance_counts`](@ref) make it. [`factor_lift`](@ref) and [`cross_sectional_assemble`](@ref) read it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`residual_variance_counts`](@ref)
  - [`cross_sectional_variance_counts`](@ref)
  - [`factor_lift`](@ref)
"""
@concrete struct ResidualVarianceCounts
    """
    `edof`: The degrees of freedom of each variance, or `nothing` when they are not known.
    """
    edof
    """
    `ediv`: The divisor of each variance, or `nothing` when the variance estimator states none.
    """
    ediv
end
"""
    residual_variance_counts(cnt::Nothing, edof, T::Integer) -> ResidualVarianceCounts
    residual_variance_counts(cnt::VarianceCount, edof::Nothing, T::Integer) -> ResidualVarianceCounts
    residual_variance_counts(cnt::VarianceCount, edof::VecNum, T::Integer) -> ResidualVarianceCounts

Degrees of freedom and divisor of each residual variance that a lift measures.

The sampling law of a residual variance needs one fact from the regression and one from the variance estimator. The regression records in `edof` the count of equally weighted observations that remain after the parameters it spent on each asset. [`variance_count`](@ref) states in `cnt` the effective count of the observations that the variance estimator reads, and its divisor. This function combines the two. Each case is a method, so no caller writes an `isnothing` test.

# Mathematical definition

```math
\\begin{align}
\\nu_{i} &= n_{i} - \\left(T - \\nu_{i}^{\\mathrm{fit}}\\right)\\,.
\\end{align}
```

Where:

  - ``\\nu_{i}``: Degrees of freedom of the residual variance of asset ``i``.
  - ``n_{i}``: Effective count of the observations that the variance estimator reads, `cnt.n`.
  - $(math_dict[:T])
  - ``\\nu_{i}^{\\mathrm{fit}}``: Degrees of freedom that the regression left, `edof`. ``T - \\nu_{i}^{\\mathrm{fit}}`` is the number of parameters it spent on the asset.

With equal weights ``n_{i} = T``, and the result is the `edof` of the regression. Under unequal weights the function subtracts the parameters that the regression spent from the effective count. This approximates the law of a weighted sum of squared residuals.

# Arguments

  - `cnt`: The count and divisor of the variance estimator, or `nothing` when it states none.
  - `edof`: The `edof` of the loadings block, or `nothing` when the regression recorded none.
  - `T`: Number of observations of the residuals.

# Returns

  - `counts::ResidualVarianceCounts`: The degrees of freedom and the divisor of each variance. Both are `nothing` when the variance estimator states no count, because neither fact is then known. `edof` alone is `nothing` when the regression recorded no count.

# Related

  - [`ResidualVarianceCounts`](@ref)
  - [`factor_lift`](@ref)
  - [`variance_count`](@ref)
  - [`VarianceCount`](@ref)
  - [`Regression`](@ref)
"""
function residual_variance_counts(::Nothing, ::Any, ::Integer)
    return ResidualVarianceCounts(nothing, nothing)
end
function residual_variance_counts(cnt::VarianceCount, ::Nothing, ::Integer)
    return ResidualVarianceCounts(nothing, cnt.m)
end
function residual_variance_counts(cnt::VarianceCount, edof::VecNum, T::Integer)
    return ResidualVarianceCounts(cnt.n .- (T .- edof), cnt.m)
end
"""
$(DocStringExtensions.TYPEDEF)

How a prior estimator adds a residual block to the covariance it lifts.

This type is an implementation detail and is not intended for direct use. [`factor_residual_config`](@ref) makes it. [`assert_factor_residual_config`](@ref) checks it, and [`HighOrderFactorPriorEstimator`](@ref) reads it.

# Fields

$(DocStringExtensions.FIELDS)

# Related

  - [`factor_residual_config`](@ref)
  - [`assert_factor_residual_config`](@ref)
  - [`HighOrderFactorPriorEstimator`](@ref)
"""
@concrete struct ResidualBlockConfiguration
    """
    `ve`: The variance estimator that sizes the residual block.
    """
    ve
    """
    `pdm`: The positive definite matrix estimator that re-conditions the covariance after a consumer removes the block, or `nothing` when the estimator adds no block.
    """
    pdm
    """
    `rsd`: Whether the estimator adds the residual block.
    """
    rsd
    """
    $(field_dict[:horizon_lift])
    """
    horizon_lift
end
"""
    factor_residual_config(pe::AbstractPriorEstimator) -> Option{<:ResidualBlockConfiguration}

Declare how a prior estimator adds a residual block to the covariance it lifts.

[`HighOrderFactorPriorEstimator`](@ref) subtracts the residual block to recover the systematic covariance, because its residual cokurtosis correction is defined on that covariance. It cannot read `ve` and the repair of `mp` off the fields of the estimator that it wraps. Its `pe` field has the bound [`AbstractLowOrderPriorEstimator_Factor_AssetFactor`](@ref), and in that bound only [`FactorPrior`](@ref) and [`FactorBlackLittermanPrior`](@ref) carry both fields. The other members wrap a prior, pool priors, or build the asset moments with no residual block, as [`AugmentedBlackLittermanPrior`](@ref) does. A field access on one of them raises a `FieldError`.

The declaration states whether the estimator added a block, and how to re-condition the covariance after a consumer removes the block. The block itself is on the loadings result, at `rr.esigma`, and the fit measured it under its own weights. A prior that embeds this estimator can give the fit weights other than those of `ve`, for example the `w` of a caller on an entropy pooling prior, or the pooled weights of an opinion pool. So a consumer reads the block off `rr`, and does not measure it again under `ve`.

Each estimator declares its answer in a method beside its own definition:

  - The two estimators that add a residual block report it.
  - A wrapper forwards the answer of the estimator that it wraps. A pooling estimator is a wrapper here, and it forwards the one estimator that its moments come from.
  - An estimator that adds no residual block returns `nothing` from an explicit method.
  - [`CrossSectionalFactorPrior`](@ref) throws an `ArgumentError`. Its block is the idiosyncratic covariance that it measured, which a variance under `ve` does not rebuild.

An answer of `nothing` and an answer whose `rsd` is `false` both mean that the estimator added no residual block, so the consumer leaves the covariance as it is.

There is no default. A fallback that returns `nothing` cannot tell an estimator that adds no residual block from an estimator whose author forgot the method. In the second case the consumer does not subtract a residual block that the covariance holds. So the method for an undeclared type throws an `ArgumentError` that names the type. [`range_tails`](@ref) uses the same rule for a per-type declaration whose absence is a defect.

# Arguments

  - `pe`: Prior estimator.

# Validation

  - Throws an `ArgumentError` when the type of `pe` declares no method.

# Returns

  - `nothing`: The estimator adds no residual block.
  - `cfg::ResidualBlockConfiguration`: The variance estimator that sizes the residual block, and the positive definite matrix estimator that re-conditions the covariance after a consumer removes the block. It also states whether the estimator adds the block, and the rule that lifts it to a horizon. A factor prior gives `pdm` from [`matrix_processing_posdef`](@ref) when `rsd` is `true`, and `nothing` when `rsd` is `false`, because no consumer repairs a covariance that has no residual block.

# Related

  - [`ResidualBlockConfiguration`](@ref)
  - [`factor_lift`](@ref)
  - [`assert_factor_residual_config`](@ref)
  - [`range_tails`](@ref)
  - [`HighOrderFactorPriorEstimator`](@ref)
  - [`FactorPrior`](@ref)
  - [`AbstractLowOrderPriorEstimator_Factor_AssetFactor`](@ref)
"""
function factor_residual_config(pe::AbstractPriorEstimator)
    return throw(ArgumentError("`factor_residual_config` is not defined for `$(nameof(typeof(pe)))`. Every concrete `AbstractPriorEstimator` must declare its residual block beside its own definition by adding a method returning a `ResidualBlockConfiguration`, forwarding the estimator it wraps, or returning `nothing` when it adds no residual block."))
end
function factor_residual_config(pe::FactorPrior)
    return ResidualBlockConfiguration(pe.ve,
                                      pe.rsd ? matrix_processing_posdef(pe.mp) : nothing,
                                      pe.rsd, pe.horizon_lift)
end
"""
    assert_factor_residual_config(pe::AbstractPriorEstimator, cfg) -> Nothing

Check the shape of a [`factor_residual_config`](@ref) answer before a consumer reads it.

A consumer reads `ve`, `pdm` and `rsd` off the answer by property access, which checks no shape. A declaration that returns a wrong value would raise a `FieldError` deep inside the correction, far from the declaration that caused it. This function checks the two shapes that the contract permits, and its error names the estimator that answered.

# Arguments

  - `pe`: Prior estimator that answered.
  - `cfg`: The answer of `factor_residual_config(pe)`.

# Validation

  - `cfg` is `nothing`, or a [`ResidualBlockConfiguration`](@ref).

# Related

  - [`factor_residual_config`](@ref)
  - [`HighOrderFactorPriorEstimator`](@ref)
"""
function assert_factor_residual_config(pe::AbstractPriorEstimator, cfg)::Nothing
    @argcheck(isnothing(cfg) || isa(cfg, ResidualBlockConfiguration),
              ArgumentError("`factor_residual_config(::$(nameof(typeof(pe))))` must return `nothing` or a `ResidualBlockConfiguration`. Got\ncfg => $(cfg)::$(typeof(cfg))."))
    return nothing
end
"""
    prior(pe::FactorPrior, X::MatNum, F::MatNum, pnl::Option{<:AssetPanel} = nothing;
          dims::Int = 1, strict::Bool = false, ts::Option{<:VecDate} = nothing,
          amsk::Option{<:AbstractMatrix{<:Bool}} = nothing,
          nx::Option{<:VecStr} = nothing, cache_reg::Bool = false,
          robust_fits::Option{<:RobustFitRecord} = nothing, kwargs...)

Compute the prior moments of asset returns from a factor model.

`pe.pe` fits the factor moments on `F`, and `pe.re` fits the loadings of the assets on the factors. [`factor_lift`](@ref) projects the factor moments onto the assets through the loadings. When `pe.rsd` is `true`, the lift adds the residual variances to the covariance. The method returns a [`LowOrderPrior`](@ref).

# Mathematical definition

The factor model maps the factor moments to the assets through the loadings matrix ``\\mathbf{B}`` and the intercepts ``\\boldsymbol{\\alpha}``:

```math
\\begin{align}
\\hat{\\boldsymbol{\\mu}} &= \\mathbf{B} \\hat{\\boldsymbol{f}} + \\boldsymbol{\\alpha}\\,, \\\\
\\hat{\\mathbf{\\Sigma}} &= \\mathbf{B} \\mathbf{\\Sigma}_f \\mathbf{B}^\\intercal + \\mathbf{\\Sigma}_\\varepsilon\\,.
\\end{align}
```

Where:

  - ``\\mathbf{B}``: ``N \\times K`` factor loadings matrix, `rr.M`.
  - ``\\hat{\\boldsymbol{f}}``: ``K \\times 1`` vector of factor expected returns.
  - ``\\boldsymbol{\\alpha}``: ``N \\times 1`` vector of regression intercepts, `rr.b`.
  - ``\\mathbf{\\Sigma}_f``: ``K \\times K`` factor covariance matrix.
  - ``\\mathbf{\\Sigma}_\\varepsilon``: ``N \\times N`` diagonal matrix of residual variances, present only when `rsd` is `true`.

`pe.pe` fits ``\\hat{\\boldsymbol{f}}`` and ``\\mathbf{\\Sigma}_f`` on `F`, and `pe.re` fits the loadings on `(X, F)`. [`factor_lift`](@ref) computes the two equations. When the factor moments state a `horizon`, the equations hold over one period, and `pe.horizon_lift` states how the asset moments reach the horizon.

# Algorithm

 1. Orient `X` and `F` with [`dims_oriented`](@ref), to `observations × assets` and `observations × factors`.
 2. Fit the wrapped prior `pe.pe` on `F` to get `f_prior`, the factor-axis prior result. The method passes `strict` to it, because `pe.pe` can be a [`BlackLittermanPrior`](@ref) or an [`EntropyPoolingPrior`](@ref), which resolve view names against a universe. The method also passes `cache_reg`, so that such a prior stores the cache that a refit under new scenario weights reads from `f_pr`.
 3. Reduce `X` to its Coverage Universe with [`coverage_reduction`](@ref). When the caller gives `amsk`, the reduction reads it in place of the active mask of `pnl`. When `f_prior` prices no factor, see [`prices_no_asset`](@ref), return [`factor_no_asset_prior`](@ref) of `f_prior` and `X`, and skip the steps below. Otherwise, fit `pe.re` on the Coverage Universe with [`factor_determined_fit`](@ref). It gives `rr` and `posterior_X` at the assets whose moments the factor moments determine. When the regression cannot fit the window, or when it determines no asset, return [`factor_no_asset_prior`](@ref) of `f_prior` and `X`. The mask of the Coverage Universe then holds the determined assets alone.
 4. Project `f_prior.mu` and `f_prior.sigma` through `rr` with [`factor_lift`](@ref) to get `mu`, `sigma`, `chol`, `esigma`, `edof` and `ediv`. The lift processes the covariance at the count of `f_prior.sigma`, from [`moment_observation_count`](@ref). When the residual variances of the lift cannot fit the window, the lift warns and returns `nothing`. Return [`factor_no_asset_prior`](@ref) of `f_prior` and `X` then, as in step 3.
 5. Write `esigma`, `edof` and `ediv` onto `rr` with [`set_idiosyncratic_covariance`](@ref). Under `pe.rsd = true` the fields hold the residual variances that the lift measured and their counts. Under `pe.rsd = false`, `esigma` and `ediv` hold `nothing`, because the lift added no residual block.
 6. Let `r` be the rows that `f_prior.X` carries, which are the last `size(f_prior.X, 1)` observations. A Scenario Cap of `pe.pe` keeps only the last rows of `F`. The asset side keeps the same rows, so the two blocks describe the same observations. With no cap, `r` is every observation. Steps 2 to 4 fit the moments over every observation, so the cut changes no moment.
 7. Write `r` and `ts[r]` onto `rr` as its row key with [`set_row_key`](@ref), or `nothing` for `ts` when `ts` is `nothing`.
 8. Assemble a [`LowOrderPrior`](@ref) over the rows `r` of `posterior_X`, with the rows `r` of the oriented `X` under `o_X`, both cut by [`scenario_window`](@ref). It holds the three lifted moments, the `w`, `ens`, `kld`, `ow` and `horizon` of the factor prior, the regression result under `rr`, and `f_prior` itself under `f_pr`. It holds no Feature Matrix `Z`, because a Feature Matrix comes from the Asset Panel on the returns data, or from a producer on the distance that reads the loadings off this result.

# Arguments

  - `pe`: Factor prior estimator.
  - `X`: Asset returns matrix (observations × assets).
  - `F`: Factor returns matrix (observations × factors).
  - $(arg_dict[:pnl_prior]) The nested prior fits the factors, and no panel describes the factor axis, so the method does not pass the panel on.
  - $(arg_dict[:dims])
  - $(arg_dict[:strict])
  - $(arg_dict[:ts]) It has one entry for each observation of `X`, and the loadings result records the entries of the rows the prior result carries, or `nothing`. The method that takes a [`ReturnsResult`](@ref) passes `rd.ts`.
  - $(arg_dict[:cvg_active_mask])
  - $(arg_dict[:cache_reg])
  - $(arg_dict[:robust_fits]) The method passes it to `pe.pe`.
  - `nx`: The names of the assets of `X`, or `nothing`. The lift reads them at the Coverage Universe, cut with [`asset_names_at`](@ref) as the covariance is.
  - `kwargs...`: Additional keyword arguments passed to matrix processing and estimators.

# Validation

  - `dims in (1, 2)`.
  - If `ts` is not `nothing`, `length(ts)` equals the number of observations of `X`. Otherwise the method raises a `DimensionMismatch`.
  - A factor prior that prices no factor is not refused. A factor prior in its warm-up is one, and so is a factor prior over a window of one row. Step 3 then gives the `NaN` estimate.
  - A factor prior that states no moment for some factors is not refused. An asset that loads on such a factor gets `NaN` in `mu` and on the diagonal of `sigma`. An asset outside the Coverage Universe gets the same.
  - A regression or a residual variance that cannot fit the values of the window is not refused. Observation weights with no entry above zero over the window are one cause, see [`fit_observation_weights`](@ref). The fit raises a [`SingularFitError`](@ref), and steps 3 and 4 give the `NaN` estimate with a warning that names the cause.

# Returns

  - `pr::LowOrderPrior`: The prior result. It holds the posterior asset returns, the mean vector, the covariance matrix, the square-root factor `chol`, the regression result and the factor prior result. When the factor prior prices no factor, `pr` is the `NaN` estimate. It is also the `NaN` estimate when the regression or the residual variances cannot fit the window. Its `X` holds the returns, and `o_X`, `chol`, `rr` and `f_pr` are `nothing`. A solve of [`optimise`](@ref) over it fails, and its fallback chain runs.

# Related

  - [`FactorPrior`](@ref)
  - [`LowOrderPrior`](@ref)
  - [`EmpiricalPrior`](@ref)
  - [`factor_determined_fit`](@ref)
  - [`factor_reconstruction`](@ref)
  - [`factor_lift`](@ref)
  - [`factor_no_asset_prior`](@ref)
  - [`warn_no_asset_prior`](@ref)
  - [`prior`](@ref)
"""
function prior(pe::FactorPrior, X::MatNum, F::MatNum, pnl::Option{<:AssetPanel} = nothing;
               dims::Int = 1, strict::Bool = false, ts::Option{<:VecDate} = nothing,
               amsk::Option{<:AbstractMatrix{<:Bool}} = nothing,
               nx::Option{<:VecStr} = nothing, cache_reg::Bool = false,
               robust_fits::Option{<:RobustFitRecord} = nothing, kwargs...)
    X, F = dims_oriented(dims, X, F)
    T = size(X, 1)
    @argcheck(isnothing(ts) || length(ts) == T,
              DimensionMismatch("ts ($(length(ts))) must have one entry for each of the $T observations of X"))
    # The regression is a per-asset fit, so it takes the Coverage Universe before it runs
    # rather than a frame after it: the lift reads the residual of each asset over the whole
    # window, which a gapped column does not have, although the regression alone fits such a
    # column on its own rows (#2370), and `chol` is the factorisation of the block, not of
    # the frame. Every block the result
    # carries is expanded at the end, the regression result included, because a Prior Result
    # has no mask field and every block it carries lives on the full asset universe.
    cmsk, Xc = coverage_reduction(X, pnl; dims = 1, amsk = dims_oriented(dims, amsk))
    # `strict` reaches the wrapped prior: `pe.pe` admits `BlackLittermanPrior` and
    # `EntropyPoolingPrior`, both of which resolve view names against a universe and honour it.
    # The factor prior stores its cache for a refit under new scenario weights, which reads
    # it from `f_pr` (#1751).
    f_prior = prior(pe.pe, F; strict = strict, cache_reg = cache_reg,
                    robust_fit_keywords(robust_fits)...)
    # A factor prior that prices no factor determines no asset, so the prior gives the `NaN`
    # estimate and fits no regression. A factor prior in its warm-up gives this case, and so
    # does a window of one row, where the regression has no fit (#2587, #2597).
    @return_no_asset_estimate(f_prior, factor_no_asset_prior(f_prior, X))
    # A factor prior that states no moment for some factors determines the moments of the
    # assets that load on the others alone. The prior gives `NaN` for the rest, as for an
    # asset outside the Coverage Universe, and the estimate when it determines none (#2598).
    # A regression that cannot fit the values of the window, such as one whose observation
    # weights hold no entry above zero, gives the estimate with its cause, as a member of an
    # `EmpiricalPrior` does (#2647, #2709).
    fd = factor_determined_fit(pe.re, Xc, F, cmsk, f_prior.mu, f_prior.sigma, "FactorPrior",
                               @log_id())
    if isnothing(fd)
        return factor_no_asset_prior(f_prior, X)
    end
    rr, Xc, posterior_X, cmsk = fd
    # The residual variances under `pe.rsd` read the observation weights of `pe.ve`, so a
    # lift that cannot fit them gives the same estimate.
    lift = factor_lift(pe.mp, pe.ve, pe.rsd, rr, f_prior.mu, f_prior.sigma, Xc, posterior_X,
                       "FactorPrior", @log_id(), moment_observation_count(f_prior, 2);
                       mtx_sqrt = pe.mtx_sqrt, horizon_lift = pe.horizon_lift,
                       horizon = f_prior.horizon, nx = asset_names_at(nx, cmsk), kwargs...)
    if isnothing(lift)
        return factor_no_asset_prior(f_prior, X)
    end
    (; mu, sigma, chol, esigma, edof, ediv) = lift
    f_one_period_sigma = stated_one_period_covariance(f_prior)
    one_period_sigma = if isnothing(f_one_period_sigma)
        nothing
    else
        lifted_covariance(factor_lift(pe.mp, pe.ve, pe.rsd, rr, one_period_mean(f_prior),
                                      f_one_period_sigma, Xc, posterior_X, "FactorPrior",
                                      @log_id(), moment_observation_count(f_prior, 2);
                                      mtx_sqrt = pe.mtx_sqrt, nx = asset_names_at(nx, cmsk),
                                      kwargs...))
    end
    # The lift already measured the residual variances, so the block carries them instead of
    # making every consumer recompute them from the reconstruction error. Under `rsd = false`
    # the lift added no residual block and `esigma` is `nothing`, which is what the field then
    # holds. The counts of the variances travel beside them, for a consumer that prices their
    # sampling error.
    rr = set_idiosyncratic_covariance(rr, esigma, edof, ediv)
    # A Scenario Cap of the factor prior keeps the last rows of `F` alone, so the asset side
    # keeps the same rows: the two blocks describe the same observations, and the row key
    # names them. The moments above were fitted over every observation.
    n = size(f_prior.X, 1)
    r = (T - n + 1):T
    rr = set_row_key(rr, r, nothing_scalar_array_getindex(ts, r))
    # No panel travels on a prior result at all: a Feature Matrix is derived from the Asset
    # Panel on the returns data, or built by a producer on the distance that reads the
    # loadings back off this result.
    #
    # The factor block *is* the prior that was fit on the factors: it needs no reconstruction,
    # because nothing here modifies the factor distribution — the asset moments are its
    # projection through `rr`.
    #
    # The asset-side `w` is the factor prior's: this estimator wraps only a factor prior, and
    # `posterior_X = F*M' + b'` has exactly `F`'s rows, so it is the only weighting in
    # existence and it is over the right observation axis. Its `ens`/`kld`/`ow` travel with it
    # — a weighting with no provenance cannot be interrogated (ADR 0046) — and so does `eoc`,
    # the count of the moments that sizes every uncertainty set built on this result.
    return LowOrderPrior(; X = expand_columns(scenario_window(n, posterior_X), cmsk),
                         o_X = scenario_window(n, X), mu = expand_moment(mu, cmsk),
                         sigma = expand_moment(sigma, cmsk),
                         chol = expand_columns(chol, cmsk), w = f_prior.w,
                         ens = f_prior.ens, eoc = f_prior.eoc, kld = f_prior.kld,
                         ow = f_prior.ow, rr = expand_regression(rr, cmsk), f_pr = f_prior,
                         horizon = f_prior.horizon,
                         one_period_sigma = expand_moment(one_period_sigma, cmsk))
end
"""
    prior(pe::FactorPrior, rd::ReturnsResult; strict::Bool = false, dims::Int = 1,
          cache_reg::Bool = false, robust_fits::Option{<:RobustFitRecord} = nothing)
        -> LowOrderPrior

Fit a Factor Prior from a [`ReturnsResult`](@ref).

This method passes the fields of `rd` to the returns-matrix method, which runs the fit. It replaces [`prior(pe::AbstractPriorEstimator, rd::ReturnsResult)`](@ref) for this estimator, so that the timestamps `rd.ts` reach the fit. The loadings result then records the timestamp of each observation that the prior result carries.

# Algorithm

 1. Check that `rd` carries asset returns and factor returns.
 2. Check that every [`UniverseSets`](@ref) of the tree of `pe` names the columns that it reads, with [`assert_universe_axis_order`](@ref). A universe in the factor prior names the factors of `rd`, because that prior reads the factor returns.
 3. Drop the observations of a Shared Series gap with [`shared_series_view`](@ref): a gap of the factor returns, and a gap of a vector benchmark under `pe.x_src = ExcessSource()`. The factor prior, the regression and the reconstruction then read the same observations.
 4. Read the asset returns with [`benchmark_relative_returns`](@ref) under `pe.x_src`, giving `X`.
 5. Call the returns-matrix method with `X`, `rd.F` and `rd.pnl`, forwarding `rd.iv`, `rd.ivpa`, `rd.ne`, `rd.E`, `rd.ts`, `rd.nx` as `nx`, `strict` and `cache_reg` as keyword arguments, and `dims = 1`, because a `ReturnsResult` holds its observations along the rows.
 6. Record the observations that step 3 dropped with [`shared_series_record`](@ref), and `pe.x_src` with [`stamp_returns_source`](@ref).

# Arguments

  - `pe`: Factor prior estimator.
  - $(arg_dict[:rd]) It must carry asset returns in `rd.X` and factor returns in `rd.F`.
  - $(arg_dict[:strict_prior_rd])
  - $(arg_dict[:dims_rd])
  - $(arg_dict[:cache_reg])
  - $(arg_dict[:robust_fits])

# Validation

  - `rd.X` is not `nothing`. Otherwise the method raises an [`IsNothingError`](@ref).
  - The rules of [`benchmark_relative_returns`](@ref).
  - `rd.F` is not `nothing`, through [`assert_factor_returns`](@ref).
  - The rules of [`assert_universe_axis_order`](@ref).
  - The rules of the returns-matrix method.

# Returns

  - `pr::LowOrderPrior`: The prior the returns-matrix method fitted.

# Related

  - [`FactorPrior`](@ref)
  - [`prior`](@ref)
  - [`ReturnsResult`](@ref)
  - [`Regression`](@ref)
"""
function prior(pe::FactorPrior, rd::ReturnsResult; strict::Bool = false, dims::Int = 1,
               cache_reg::Bool = false, robust_fits::Option{<:RobustFitRecord} = nothing)
    @argcheck(!isnothing(rd.X), IsNothingError)
    assert_factor_returns(pe, rd.F)
    assert_universe_axis_order(pe, rd)
    T = size(rd.X, 1)
    rows = shared_series_rows(rd, pe.x_src, true)
    rd = shared_series_view(rd, pe.x_src, true)
    pr = prior(shared_series_estimator(pe, rows, T),
               benchmark_relative_returns(rd, pe.x_src), rd.F, rd.pnl; iv = rd.iv,
               ivpa = rd.ivpa, ne = rd.ne, E = rd.E, ts = rd.ts, nx = rd.nx,
               strict = strict, dims = 1, cache_reg = cache_reg,
               robust_fit_keywords(robust_fits)...)
    return stamp_returns_source(shared_series_record(pr, rows, T), pe)
end

export FactorPrior
