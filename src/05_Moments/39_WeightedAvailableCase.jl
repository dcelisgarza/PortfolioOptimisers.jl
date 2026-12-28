"""
$(DocStringExtensions.TYPEDSIGNATURES)

Refuses a weighted available-case fit in which no asset has an observation of positive weight.

An asset with no observation of positive weight has no weighted value, and its entry is `NaN`, as [`has_positive_weight`](@ref) states. When no asset of the block has such an observation, the whole fit has no value. A view can cut fixed weights to such a window, and a [`DynamicAbstractWeights`](@ref) can resolve to zeros on it. Then the fit raises a [`SingularFitError`](@ref), as every weighted fit does, see [`fit_observation_weights`](@ref). A prior catches it and gives the `NaN` estimate. A block with no valid entry is a matter of coverage and not of the weights, so the function passes it.

# Algorithm

 1. Ask [`has_weighted_asset`](@ref) whether an asset has a valid observation of positive weight.
 2. When no asset has one and the block holds a valid entry, raise.

# Arguments

  - `Xo`: The oriented block, `observations × assets`.
  - `msk`: The valid entries of the block.
  - $(arg_dict[:oow])

# Validation

  - An asset has an observation of positive weight, or `msk` holds no valid entry. Otherwise the function raises a [`SingularFitError`](@ref).

# Returns

  - `nothing`.

# Related

  - [`fit_observation_weights`](@ref)
  - [`has_weighted_asset`](@ref)
  - [`SingularFitError`](@ref)
"""
function assert_weighted_assets(Xo::MatNum, msk::AbstractMatrix{Bool}, w::ObsWeights)
    @argcheck(has_weighted_asset(Xo, msk, w) || !any(msk),
              SingularFitError("the observation weights have no entry above zero on the valid observations of any asset, so no asset has a weighted value, and the available-case fit has none. A view that cuts fixed weights to the window gives such weights, and so does a `DynamicAbstractWeights` that resolves to zeros on it. Give weights with an entry above zero in each window."))
    return nothing
end
"""
    has_weighted_asset(Xo::MatNum, msk::AbstractMatrix{Bool}, w::DynamicAbstractWeights) -> Bool
    has_weighted_asset(::MatNum, msk::AbstractMatrix{Bool}, w::StatsBase.AbstractWeights) -> Bool

Returns `true` when an asset of the block has a valid observation of positive weight.

[`assert_weighted_assets`](@ref) asks it before each weighted available-case fit, so the common case must cost no copy. Fixed weights do not depend on the sample, so their method reads the block in place. A dynamic weight resolves on the valid observations of each asset, as in the fit, so its method reads the observed sample of each asset.

# Algorithm

The method that Julia selects on the type of `w` is the algorithm.

 1. A [`DynamicAbstractWeights`](@ref): walk the assets in order. Read the observed sample of each with [`observed_sample`](@ref). Stop at the first asset that [`has_positive_weight`](@ref).
 2. A weight vector: check its length with [`observed_weights`](@ref) when it does not have one entry for each observation. Then stop at the first valid entry whose weight is above zero.

# Arguments

  - `Xo`: The oriented block, `observations × assets`.
  - `msk`: The valid entries of the block.
  - $(arg_dict[:oow])

# Validation

  - A weight vector has one entry for each row of the block. Otherwise [`observed_weights`](@ref) raises a `DimensionMismatch`, as the fit does.

# Returns

  - `flag::Bool`: `true` when an asset has a valid observation of positive weight.

# Related

  - [`assert_weighted_assets`](@ref)
  - [`has_positive_weight`](@ref)
  - [`observed_sample`](@ref)
"""
function has_weighted_asset(Xo::MatNum, msk::AbstractMatrix{Bool},
                            w::DynamicAbstractWeights)
    return any(axes(Xo, 2)) do j
        x, wj = observed_sample(view(Xo, :, j), w, view(msk, :, j))
        return has_positive_weight(wj, length(x))
    end
end
function has_weighted_asset(::MatNum, msk::AbstractMatrix{Bool},
                            w::StatsBase.AbstractWeights)
    # A vector of the wrong length raises the error of the cut that the fit makes.
    if length(w) != size(msk, 1)
        observed_weights(w, trues(size(msk, 1)))
    end
    return any(I -> msk[I] && w[first(Tuple(I))] > zero(eltype(w)), CartesianIndices(msk))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the weighted available-case mean of each asset, over the valid observations of that asset.

An available-case fit under observation weights reads each asset over its own valid observations. Each observation that the fit drops takes its weight with it, through [`observed_sample`](@ref). The kept weights keep their type and are not scaled, and a [`DynamicAbstractWeights`](@ref) resolves on the observations of the asset. An asset with no observation of positive weight has no mean, so its entry is `NaN`, as [`has_positive_weight`](@ref) states.

# Arguments

  - `Xo`: The oriented block, `observations × assets`.
  - `msk`: The valid entries of the block, after the fold-time rule of the policy, from [`coverage_valid_block`](@ref).
  - $(arg_dict[:oow])

# Returns

  - `mu::VecNum`: The weighted mean of each asset over its valid observations, or `NaN`.

# Related

  - [`observed_sample`](@ref)
  - [`has_positive_weight`](@ref)
  - [`coverage_valid_block`](@ref)
"""
function weighted_coverage_centres(Xo::MatNum, msk::AbstractMatrix{Bool}, w::ObsWeights)
    Tf = eltype(Xo)
    return map(axes(Xo, 2)) do j
        x, wj = observed_sample(view(Xo, :, j), w, view(msk, :, j))
        return has_positive_weight(wj, length(x)) ? Tf(sample_mean(x, wj)) : Tf(NaN)
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

The weighted method of the available-case arm of [`coverage_mean`](@ref). An estimator with observation weights and a [`CoveragePolicy`](@ref) calls it.

A weighted mean does not fold, because the weights of a sample describe the whole sample. So this arm makes one pass over the block, in place of the fold of the unweighted arm. It reads the same valid entries and the same admission as that arm.

# Algorithm

 1. Read the valid entries of the block and the bookkeeping of each asset with [`coverage_valid_block`](@ref).
 2. Refuse a block in which no asset has an observation of positive weight, with [`assert_weighted_assets`](@ref).
 3. Take the weighted mean of each asset over its valid observations with [`weighted_coverage_centres`](@ref).
 4. Admit the assets with [`coverage_admission`](@ref), against the observation count of each asset.
 5. Put the means in a frame with [`coverage_frame`](@ref), and orient the result as the `dims` of the caller sets.

# Related

  - [`coverage_mean`](@ref)
  - [`weighted_coverage_centres`](@ref)
  - [`observed_sample`](@ref)
"""
function coverage_mean(me::SimpleExpectedReturns{<:ObsWeights}, cvg::CoveragePolicy,
                       X::MatNum; dims::Int = 1,
                       active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
    assert_dims(dims)
    Xo, msk, _, active, stale = coverage_valid_block(X, active_mask, cvg.alg; dims = dims)
    assert_weighted_assets(Xo, msk, me.w)
    nu = vec(count(msk; dims = 1))
    cmsk = coverage_admission(cvg, CoverageCounts(nu, nothing, active, stale, nothing),
                              size(Xo, 1))
    mu = coverage_frame(weighted_coverage_centres(Xo, msk, me.w), nu, cmsk)
    return isone(dims) ? permutedims(mu) : reshape(mu, :, 1)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the weighted variance of one asset over its observed sample, or `NaN` when the sample gives it no value.

The function reads the observations that `obs` marks, with their weights, through [`observed_sample`](@ref). The variance takes the bias correction of the type of the weights on that sample, through [`weighted_moment`](@ref). A sample with no observation of positive weight is `NaN`, and so is a sample whose divisor is not positive.

# Arguments

  - `x`: The returns of the asset.
  - $(arg_dict[:oow])
  - `obs`: `true` at each observation that the fit reads.
  - `corrected`: The bias correction of the estimator.

# Returns

  - `sigma2::Number`: The weighted variance, or `NaN`.

# Related

  - [`observed_sample`](@ref)
  - [`weighted_moment`](@ref)
  - [`has_positive_weight`](@ref)
"""
function weighted_observed_variance(x::VecNum, w::ObsWeights, obs::AbstractVector{Bool},
                                    corrected::Bool)
    xo, wo = observed_sample(x, w, obs)
    Tf = eltype(x)
    return if has_positive_weight(wo, length(xo))
        mu = sample_mean(xo, wo)
        Tf(weighted_moment(c -> Statistics.var(xo, wo; corrected = c, mean = mu), wo,
                           corrected))
    else
        Tf(NaN)
    end
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

The weighted method of the available-case arm of [`coverage_variance`](@ref). A [`SimpleVariance`](@ref) with observation weights and a [`CoveragePolicy`](@ref) calls it.

Each asset is centred on its weighted mean over its own valid observations, as `StatsBase` centres a weighted variance. The arm refuses a `mean` from the caller, as the unweighted arm does.

# Algorithm

 1. Refuse a `mean` from the caller.
 2. Read the valid entries of the block and the bookkeeping of each asset with [`coverage_valid_block`](@ref).
 3. Refuse a block in which no asset has an observation of positive weight, with [`assert_weighted_assets`](@ref).
 4. Take the weighted variance of each asset over its valid observations with [`weighted_observed_variance`](@ref).
 5. Admit the assets with [`coverage_admission`](@ref), and put the variances in a frame with [`coverage_frame`](@ref).
 6. Change the variance to the result that `f` asks for with [`coverage_moment_map`](@ref). Orient the result as the `dims` of the caller sets.

# Related

  - [`coverage_variance`](@ref)
  - [`weighted_observed_variance`](@ref)
  - [`observed_sample`](@ref)
"""
function coverage_variance(f::F, ve::SimpleVariance{<:Any, <:ObsWeights},
                           cvg::CoveragePolicy, ::AbstractExpectedReturnsEstimator,
                           X::MatNum; dims::Int = 1, mean = nothing,
                           active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing,
                           kwargs...) where {F}
    assert_dims(dims)
    @argcheck(isnothing(mean),
              ArgumentError("an available-case variance centres each asset on that asset's own observations, so it cannot take a centre fitted over the whole window. Pass `mean = nothing`, or clear `cvg`."))
    Xo, msk, _, active, stale = coverage_valid_block(X, active_mask, cvg.alg; dims = dims)
    assert_weighted_assets(Xo, msk, ve.w)
    nu = vec(count(msk; dims = 1))
    cmsk = coverage_admission(cvg, CoverageCounts(nu, nothing, active, stale, nothing),
                              size(Xo, 1))
    v = [weighted_observed_variance(view(Xo, :, j), ve.w, view(msk, :, j), ve.corrected)
         for j in axes(Xo, 2)]
    val = coverage_moment_map(f, coverage_frame(v, nu, cmsk))
    return isone(dims) ? permutedims(val) : reshape(val, :, 1)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

The weighted method of the vector arm of [`coverage_variance`](@ref). A [`SimpleVariance`](@ref) with observation weights and a [`CoveragePolicy`](@ref) calls it on the series of one asset.

The fit reads the finite entries of the series with their weights, through [`weighted_observed_variance`](@ref). The method compares the coverage floor with the fraction of finite entries, and it returns `NaN` when the policy does not admit the asset. It refuses a `mean` from the caller, as the matrix method does. The series is the only asset of the fit. Weights with no entry above zero on its finite entries raise a [`SingularFitError`](@ref), through [`assert_weighted_assets`](@ref).

# Related

  - [`coverage_variance`](@ref)
  - [`weighted_observed_variance`](@ref)
  - [`admits`](@ref)
"""
function coverage_variance(f::F, ve::SimpleVariance{<:Any, <:ObsWeights},
                           cvg::CoveragePolicy, X::VecNum; mean = nothing) where {F}
    @argcheck(isnothing(mean),
              ArgumentError("an available-case variance centres each asset on that asset's own observations, so it cannot take a centre fitted over the whole window. Pass `mean = nothing`, or clear `cvg`."))
    obs = isfinite.(X)
    assert_weighted_assets(reshape(X, :, 1), reshape(obs, :, 1), ve.w)
    share = count_share(count(obs), max(length(X), 1), cvg.min_coverage)
    v = if admits(cvg.alg, share, true, 0, cvg.min_coverage)
        weighted_observed_variance(X, ve.w, obs, ve.corrected)
    else
        eltype(X)(NaN)
    end
    return coverage_moment_map(f, v)
end
"""
    weighted_correlation_estimator(ce::StatsBase.CovarianceEstimator,
                                   w::StatsBase.AbstractWeights)
        -> StatsBase.CovarianceEstimator
    weighted_correlation_estimator(ce::StatsBase.SimpleCovariance,
                                   w::StatsBase.AbstractWeights) -> StatsBase.SimpleCovariance

Returns the estimator that a weighted correlation of [`GeneralCovariance`](@ref) calls.

A correlation does not read the divisor of the weights, because the divisor cancels between the covariance and the two standard deviations. But a divisor that is not positive gives a variance at or below zero, and the square root of the diagonal then has no value, or throws. Frequency weights that sum to one or less give such a divisor under the correction. So the `StatsBase.SimpleCovariance` method returns an uncorrected estimator when the corrected divisor is not positive. The divisor of an uncorrected fit is the sum of the weights, which is positive. A positive divisor keeps `ce`, so a valid correlation does not change. A sample with fewer than two observations of positive weight then has no correlation off the diagonal, as [`weighted_correlation_guard`](@ref) states. The method reads the divisor of `StatsBase` and not the divisor of [`weighted_moment_correction`](@ref), because the corrected estimator divides by the divisor of `StatsBase`. A divisor of analytic weights that lost some of its digits still gives the correlation, because the divisor cancels. A divisor that lost all of them is zero, and the uncorrected estimator then gives the correlation.

The fallback returns `ce` without change, because the library does not know the divisor of any other estimator.

# Arguments

  - $(arg_dict[:ce])
  - `w`: The resolved observation weights of the fit.

# Returns

  - `ce`: The estimator of the correlation.

# Related

  - [`weighted_correlation_guard`](@ref)
  - [`weighted_moment_correction`](@ref)
  - [`cor(ce::GeneralCovariance, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)`](@ref)
"""
function weighted_correlation_estimator(ce::StatsBase.CovarianceEstimator,
                                        ::StatsBase.AbstractWeights)
    return ce
end
function weighted_correlation_estimator(ce::StatsBase.SimpleCovariance,
                                        w::StatsBase.AbstractWeights)
    return if inv(StatsBase.varcorrection(w, ce.corrected)) > zero(eltype(w))
        ce
    else
        StatsBase.SimpleCovariance(; corrected = false)
    end
end
"""
    coverage_inner_corrected(w::Option{<:ObsWeights}, ce::StatsBase.CovarianceEstimator) -> Bool
    coverage_inner_corrected(w::Nothing, ce::GeneralCovariance) -> Bool
    coverage_inner_corrected(w::ObsWeights, ce::GeneralCovariance) -> Bool

Refuses the inner estimator of a [`Covariance`](@ref) that its available-case arm cannot fit, and returns its bias correction.

The type of the weights of the `Covariance` selects the arm. With no weights the arm folds, through [`partial_fit_corrected`](@ref). The available-case arm reads the weights of the `Covariance` alone, so an inner [`GeneralCovariance`](@ref) with weights of its own is refused, and the message tells the caller to set the weights on the `Covariance`. With weights the arm makes one pass. The weights of the `Covariance` replace the weights of a `GeneralCovariance`, as [`library_covariance_estimator`](@ref) states, so the function passes through a `GeneralCovariance` without reading its weights. In each arm, [`partial_fit_corrected`](@ref) reads the flag of the `StatsBase.SimpleCovariance`, and it refuses every other estimator.

[`assert_coverage_fittable`](@ref) calls the function at construction, and the weighted available-case arm of [`coverage_covariance`](@ref) calls it for the correction of its pairs.

# Arguments

  - `w`: The observation weights of the `Covariance`, or `nothing`.
  - $(arg_dict[:ce])

# Returns

  - `corrected::Bool`: The bias correction of the innermost `StatsBase.SimpleCovariance`.

# Related

  - [`assert_coverage_fittable`](@ref)
  - [`partial_fit_corrected`](@ref)
"""
function coverage_inner_corrected(::Option{<:ObsWeights}, ce::StatsBase.CovarianceEstimator)
    return partial_fit_corrected(ce)
end
function coverage_inner_corrected(::Nothing, ce::GeneralCovariance)
    @argcheck(isnothing(ce.w),
              ArgumentError("a `Covariance` with a `CoveragePolicy` reads the observation weights of its own `w`, and not the weights of its inner `GeneralCovariance`. Set the weights on the `Covariance`, as `Covariance(; w = w, cvg = cvg)`, or clear `cvg`."))
    return partial_fit_corrected(ce.ce)
end
function coverage_inner_corrected(::ObsWeights, ce::GeneralCovariance)
    return partial_fit_corrected(ce.ce)
end
"""
    weighted_pair_sample(alg::FullMoment, Xo::MatNum, msk::AbstractMatrix{Bool},
                         w::ObsWeights) -> Tuple
    weighted_pair_sample(alg::SemiMoment, Xo::MatNum, msk::AbstractMatrix{Bool},
                         w::ObsWeights) -> Tuple

Returns the sample that each pair of a weighted available-case covariance reads, and the centre of the pair.

The two moment algorithms take the centre at a different level, as the unweighted arms do. [`FullMoment`](@ref) centres each pair on the weighted mean of the observations that the pair shares, so the pair reads the block itself and `StatsBase` centres it. [`SemiMoment`](@ref) clips each asset about its own weighted available-case mean, with [`weighted_coverage_centres`](@ref), and it takes the co-moment about zero.

# Arguments

  - `alg`: The moment algorithm of the estimator.
  - `Xo`: The oriented block, `observations × assets`.
  - `msk`: The valid entries of the block.
  - $(arg_dict[:oow])

# Returns

  - `(D, mean)::Tuple`: The matrix that each pair reads, and the `mean` keyword of the pair fit.

# Related

  - [`weighted_pair_covariance`](@ref)
  - [`coverage_comoment_deviations`](@ref)
"""
function weighted_pair_sample(::FullMoment, Xo::MatNum, ::AbstractMatrix{Bool},
                              ::ObsWeights)
    return Xo, nothing
end
function weighted_pair_sample(alg::SemiMoment, Xo::MatNum, msk::AbstractMatrix{Bool},
                              w::ObsWeights)
    D = coverage_comoment_deviations(alg, Xo, weighted_coverage_centres(Xo, msk, w))
    return D, zeros(eltype(D), 1, 2)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the weighted covariance of the pair of assets `i` and `j` over the observations that both share, and the two weighted variances over them. Each one is `NaN` when the sample gives it no value. The weights of the fit come last, under a dynamic weight.

The pair reads the rows at which both assets are valid, with their weights, through [`observed_sample`](@ref). A [`DynamicAbstractWeights`](@ref) resolves on those rows of `Xo`. The covariance goes through [`robust_cov`](@ref) with a `StatsBase.SimpleCovariance`, the call of the weighted path of [`GeneralCovariance`](@ref). It takes the divisor of [`weighted_moment`](@ref), which writes `NaN` when the divisor of the weights is not positive. A pair with no observation of positive weight is `NaN`.

# Arguments

  - `D`: The matrix that the pair reads, from [`weighted_pair_sample`](@ref).
  - `Xo`: The oriented block, on which a dynamic weight resolves.
  - `msk`: The valid entries of the block.
  - $(arg_dict[:oow])
  - `i`, `j`: The two assets.
  - `corrected`: The bias correction of the covariance.
  - `mean`: The centre of the pair, or `nothing` for its weighted mean.

# Returns

  - `(sigma_ij, v_i, v_j, w_ij)::Tuple`: The weighted covariance of the pair, the weighted variances of assets `i` and `j` over its observations, and the weights of those observations. The three numbers are `NaN` together. Fixed weights need no comparison with [`is_own_sample`](@ref), so the last entry is `nothing` for them.

# Related

  - [`weighted_pair_sample`](@ref)
  - [`observed_sample`](@ref)
  - [`robust_cov`](@ref)
"""
function weighted_pair_covariance(D::MatNum, Xo::MatNum, msk::AbstractMatrix{Bool},
                                  w::ObsWeights, i::Integer, j::Integer, corrected::Bool,
                                  mean)
    obs = view(msk, :, i) .& view(msk, :, j)
    _, wo = observed_sample(view(Xo, :, [i, j]), w, obs)
    # Fixed weights that store a range change their type at a cut, and a return of them allocates.
    w_ij = isa(w, DynamicAbstractWeights) ? wo : nothing
    Tf = eltype(D)
    if !has_positive_weight(wo, count(obs))
        return Tf(NaN), Tf(NaN), Tf(NaN), w_ij
    end
    sigma = robust_cov(StatsBase.SimpleCovariance(; corrected = corrected), D[obs, [i, j]],
                       wo; mean = mean)
    return Tf(sigma[1, 2]), Tf(sigma[1, 1]), Tf(sigma[2, 2]), w_ij
end
"""
    own_sample_weights(Xo::MatNum, msk::AbstractMatrix{Bool}, w::DynamicAbstractWeights) -> AbstractVector
    own_sample_weights(::MatNum, ::AbstractMatrix{Bool}, ::StatsBase.AbstractWeights) -> Nothing

Returns the weights that the variance of each asset takes on the diagonal of a weighted available-case covariance.

A [`DynamicAbstractWeights`](@ref) can read the values, so the weights of a pair can differ from the weights of each of its assets. [`is_own_sample`](@ref) compares the two. The weights resolve as in the fit of the diagonal, which reads the asset as a pair with itself. Fixed weights do not depend on the values. They need no comparison, and their method returns `nothing`.

# Arguments

  - `Xo`: The oriented block, on which a dynamic weight resolves.
  - `msk`: The valid entries of the block.
  - $(arg_dict[:oow])

# Returns

  - `own::Option{<:AbstractVector}`: The resolved weights of each asset over its valid observations, or `nothing` for fixed weights.

# Related

  - [`is_own_sample`](@ref)
  - [`weighted_pair_block!`](@ref)
  - [`observed_sample`](@ref)
"""
function own_sample_weights(Xo::MatNum, msk::AbstractMatrix{Bool},
                            w::DynamicAbstractWeights)
    return map(axes(Xo, 2)) do j
        return last(observed_sample(view(Xo, :, [j, j]), w, view(msk, :, j)))
    end
end
function own_sample_weights(::MatNum, ::AbstractMatrix{Bool}, ::StatsBase.AbstractWeights)
    return nothing
end
"""
    is_own_sample(::Nothing, ::Nothing, nu::AbstractMatrix{<:Integer}, i::Integer, j::Integer) -> Bool
    is_own_sample(own::AbstractVector, wo::VecNum, ::AbstractMatrix{<:Integer}, i::Integer, ::Integer) -> Bool

Returns `true` when the fit of the pair `i`, `j` reads asset `i` as the fit of asset `i` alone does.

The two fits then take one variance of asset `i`, and the pair divides by the entry on the diagonal. Two fits of the same terms can round differently, and the one number keeps every bit.

# Algorithm

The method that Julia selects on `own` is the algorithm.

 1. `nothing`, for fixed weights: compare the counts of the observations. The observations of the pair are among those of the asset, so equal counts are equal observations, and their weights are the same.
 2. The weights of each asset, for a dynamic weight: compare them with the weights of the pair, with no tolerance. Equal weights have one length, so their observations are the same too.

# Arguments

  - `own`: The weights of [`own_sample_weights`](@ref).
  - `wo`: The weights of the pair, or `nothing` for fixed weights.
  - `nu`: The count of the shared observations of each pair, with the count of each asset on its diagonal.
  - `i`, `j`: The two assets.

# Returns

  - `flag::Bool`: `true` when the pair and the asset take one sample with one set of weights.

# Related

  - [`own_sample_weights`](@ref)
  - [`weighted_pair_block!`](@ref)
"""
function is_own_sample(::Nothing, ::Nothing, nu::AbstractMatrix{<:Integer}, i::Integer,
                       j::Integer)
    return nu[i, j] == nu[i, i]
end
function is_own_sample(own::AbstractVector, wo::VecNum, ::AbstractMatrix{<:Integer},
                       i::Integer, ::Integer)
    return own[i] == wo
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the weighted covariance of every pair of assets over its shared observations, and writes the variances over those observations into `V`.

# Algorithm

 1. Take the weights of each asset with [`own_sample_weights`](@ref), which gives `nothing` for fixed weights.
 2. Compare the counts of the pairs under fixed weights. They are equal exactly where every asset has the same observations. The variances of a pair are then those of the diagonal, and the method makes no matrix for `V`.
 3. Fit each pair of the upper triangle with [`weighted_pair_covariance`](@ref), and mirror the covariance. The diagonal entry of each asset comes before the pairs of that column.
 4. Write the variance of asset `i` in the entry `[i, j]` of the matrix and that of asset `j` in the entry `[j, i]`. An asset that [`is_own_sample`](@ref) finds in the pair takes its entry on the diagonal.
 5. Put the matrix in `V` when an entry is not one of the diagonal. Otherwise `V` stays empty, and the covariance keeps every bit.

# Arguments

  - `V`: The squares of [`shared_row_squares`](@ref). The method writes them in place.
  - `D`: The matrix that the pairs read, from [`weighted_pair_sample`](@ref).
  - `Xo`: The oriented block, on which a dynamic weight resolves.
  - `msk`: The valid entries of the block.
  - $(arg_dict[:oow])
  - `nu`: The count of the shared observations of each pair.
  - `corrected`: The bias correction of the covariance.
  - `mean`: The centre of a pair, or `nothing` for its weighted mean.

# Returns

  - `sigma::MatNum`: The covariance of each pair, `NaN` where its weighted sample gives none.

# Related

  - [`weighted_pair_covariance`](@ref)
  - [`is_own_sample`](@ref)
  - [`shared_row_squares`](@ref)
  - [`coverage_pair_covariance`](@ref)
"""
function weighted_pair_block!(V::Option{<:Base.RefValue}, D::MatNum, Xo::MatNum,
                              msk::AbstractMatrix{Bool}, w::ObsWeights,
                              nu::AbstractMatrix{<:Integer}, corrected::Bool, mean)
    sigma = Matrix{eltype(D)}(undef, size(nu))
    own = isnothing(V) ? nothing : own_sample_weights(Xo, msk, w)
    A = isnothing(V) || (isnothing(own) && allequal(nu)) ? nothing : similar(sigma)
    one_variance = true
    # The descent of `i` fits the diagonal entry of `j` before the pairs that read it.
    for j in axes(nu, 2), i in j:-1:1
        sij, vi, vj, wo = weighted_pair_covariance(D, Xo, msk, w, i, j, corrected, mean)
        sigma[i, j] = sigma[j, i] = sij
        if !isnothing(A)
            own_i = is_own_sample(own, wo, nu, i, j)
            own_j = is_own_sample(own, wo, nu, j, i)
            A[i, j] = ifelse(own_i, sigma[i, i], vi)
            A[j, i] = ifelse(own_j, sigma[j, j], vj)
            one_variance &= own_i & own_j
        end
    end
    if !isnothing(V) && !one_variance
        V[] = A
    end
    return sigma
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

The weighted [`FullMoment`](@ref) and [`SemiMoment`](@ref) method of the available-case arm of [`coverage_covariance`](@ref). It computes the weighted available-case covariance of a [`Covariance`](@ref) with observation weights and a [`CoveragePolicy`](@ref). The unweighted methods take `nothing` in the slot of the weights, so the two arms do not overlap.

Each pair reads the observations that its two assets share, with their weights, through [`weighted_pair_covariance`](@ref). The arm reads the valid entries, the admission and the peel of the unweighted arms, so the two arms read one universe. The counts of the admission are counts of observations, and the weights do not change them. A pair whose weighted sample gives no covariance is `NaN`, also when it shares observations: every shared observation can have a weight of zero, or the divisor of the weights can be not positive. The peel counts no observation for such a pair, so the pair is undetermined, and the peel removes an asset of it or refuses it under `strict`, as it does for a pair with no shared observation.

The fit of a pair gives the two variances over its shared observations too. The `pair_variance` rule of the policy normalises the pair by them, as in the unweighted arms. A [`DynamicAbstractWeights`](@ref) that reads the values gives a pair weights of its own. [`SharedRowVariance`](@ref) then normalises the pair by the two variances under those weights, also when every asset has the same observations.

# Algorithm

 1. Refuse a `mean` from the caller. Read the bias correction of the inner estimator with [`coverage_inner_corrected`](@ref).
 2. Read the valid entries of the block and the bookkeeping of each asset with [`coverage_valid_block`](@ref).
 3. Refuse a block in which no asset has an observation of positive weight, with [`assert_weighted_assets`](@ref).
 4. Take the sample and the centre of each pair with [`weighted_pair_sample`](@ref).
 5. Count the shared observations of each pair, and take its covariance and the variances over its shared observations with [`weighted_pair_block!`](@ref).
 6. Admit the assets with [`coverage_admission`](@ref), and peel the assets of the undetermined pairs with [`coverage_peel`](@ref). The peel reads a count of zero at each pair whose entry is `NaN`.
 7. Put the matrix in a frame with [`coverage_frame`](@ref). Normalise the pairs under the `pair_variance` rule with [`coverage_pair_covariance`](@ref).
 8. Rescale it to a unit diagonal when the verb is `Statistics.cor`, with [`coverage_correlation`](@ref).

# Arguments

  - `f`: `Statistics.cov` or `Statistics.cor`.
  - `ce`: The covariance estimator.
  - `cvg`: The policy of the estimator.
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `mean`: Must be `nothing`.
  - `active_mask`: The active mask of the Asset Panel, or `nothing`.
  - `strict`: Whether a peel refuses rather than warns.
  - `kwargs...`: Ignored. The unweighted arms take them too.

# Returns

  - `val::MatNum`: The covariance or the correlation matrix.

# Related

  - [`coverage_covariance`](@ref)
  - [`weighted_pair_block!`](@ref)
  - [`coverage_pair_covariance`](@ref)
  - [`coverage_peel`](@ref)
"""
function coverage_covariance(f::F,
                             ce::Covariance{<:Any, <:Any, <:Union{FullMoment, SemiMoment},
                                            <:ObsWeights}, cvg::CoveragePolicy, X::MatNum;
                             dims::Int = 1, mean = nothing,
                             active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing,
                             strict::Bool = false, kwargs...) where {F}
    assert_dims(dims)
    @argcheck(isnothing(mean),
              ArgumentError("an available-case covariance centres each asset on that asset's own observations, so it cannot take a centre fitted over the whole window. Pass `mean = nothing`, or clear `cvg`."))
    corrected = coverage_inner_corrected(ce.w, ce.ce)
    Xo, msk, _, active, stale = coverage_valid_block(X, active_mask, cvg.alg; dims = dims)
    assert_weighted_assets(Xo, msk, ce.w)
    D, m = weighted_pair_sample(ce.alg, Xo, msk, ce.w)
    N = size(Xo, 2)
    nu = Matrix{Int}(undef, N, N)
    for j in 1:N, i in 1:j
        nu[i, j] = nu[j, i] = count(t -> msk[t, i] & msk[t, j], axes(msk, 1))
    end
    V = shared_row_squares(cvg.pair_variance, eltype(D))
    sigma = weighted_pair_block!(V, D, Xo, msk, ce.w, nu, corrected, m)
    # A pair whose weighted sample gives no covariance is undetermined, also when the pair
    # shares observations, so the peel counts no observation for it.
    nd = map((s, n) -> isnan(s) ? zero(n) : n, sigma, nu)
    cmsk = coverage_peel(cvg,
                         coverage_admission(cvg,
                                            CoverageCounts(nu, nothing, active, stale,
                                                           nothing), size(Xo, 1)), nd,
                         corrected, strict)
    # The entries of `V` are variances already, so a pair with an observation has a weight of one.
    sigma = coverage_pair_covariance(>(0), cvg.pair_variance,
                                     coverage_frame(sigma, nu, cmsk), V, nu)
    return coverage_correlation(f, sigma)
end
# A weighted fit does not fold, so the location is not in a state. It is the weighted mean of each
# asset over its own valid observations, the diagonal of the centres of the pairs.
# `forecast_location` documents every method.
function forecast_location(ce::Covariance{<:Any, <:Any, <:Any, <:ObsWeights},
                           cvg::CoveragePolicy, X::MatNum; dims::Int = 1,
                           active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing,
                           kwargs...)
    Xo, msk = coverage_valid_block(X, active_mask, cvg.alg; dims = dims)
    assert_weighted_assets(Xo, msk, ce.w)
    return weighted_coverage_centres(Xo, msk, ce.w)
end
function forecast_location(ve::SimpleVariance{<:Any, <:ObsWeights}, cvg::CoveragePolicy,
                           X::MatNum; dims::Int = 1,
                           active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing,
                           kwargs...)
    Xo, msk = coverage_valid_block(X, active_mask, cvg.alg; dims = dims)
    assert_weighted_assets(Xo, msk, ve.w)
    return weighted_coverage_centres(Xo, msk, ve.w)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the weighted co-moment of one cell of a higher-order available-case fit, or `NaN` when the cell has no observation of positive weight.

The cell reads the observations at which every asset of `idx` is valid, with their weights, through [`observed_sample`](@ref). A [`DynamicAbstractWeights`](@ref) resolves on those rows of `Xo`. The co-moment is the weighted mean of the product of the deviations of the assets of the cell. A higher-order co-moment takes no bias correction, so the divisor is the sum of the kept weights, as the count of observations is the divisor of the unweighted arm.

# Arguments

  - `Y`: The deviations of each asset from its weighted available-case centre, `observations × assets`.
  - `Xo`: The oriented block, on which a dynamic weight resolves.
  - `msk`: The valid entries of the block.
  - $(arg_dict[:oow])
  - `idx`: The assets of the cell, as a vector or a tuple of indices.

# Returns

  - `m::Number`: The weighted co-moment of the cell, or `NaN`.

# Related

  - [`weighted_comoment`](@ref)
  - [`observed_sample`](@ref)
  - [`has_positive_weight`](@ref)
"""
function weighted_comoment_cell(Y::MatNum, Xo::MatNum, msk::AbstractMatrix{Bool},
                                w::ObsWeights,
                                idx::Union{AbstractVector{<:Integer},
                                           Tuple{Vararg{Integer}}})
    cols = collect(idx)
    obs = vec(all(view(msk, :, cols); dims = 2))
    _, wo = observed_sample(view(Xo, :, cols), w, obs)
    if !has_positive_weight(wo, count(obs))
        return convert(eltype(Y), NaN)
    end
    return convert(eltype(Y), Statistics.mean(vec(prod(Y[obs, cols]; dims = 2)), wo))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Builds the weighted available-case co-moment of order `K`, as an array of `K` axes of one entry for each asset.

The co-moment is symmetric in its `K` indices, so the function computes each cell once, with [`weighted_comoment_cell`](@ref). It walks the cells in column-major order. The permutation of a cell whose indices descend has the smallest linear index of all the permutations of that cell, so the walk reaches it first. The function computes the value there, and every other permutation copies it. The dense layouts of the library are reshapes of this array: the coskewness is `N × N²` and the cokurtosis is `N² × N²`.

A cell reads the rows of its own assets, and a dynamic weight resolves on each cell, so the function cannot take the products of the expansions that the unweighted arm takes.

# Arguments

  - `Y`: The deviations of each asset from its weighted available-case centre.
  - `Xo`: The oriented block, on which a dynamic weight resolves.
  - `msk`: The valid entries of the block.
  - $(arg_dict[:oow])
  - `::Val{K}`: The order of the co-moment.

# Returns

  - `A::Array`: The co-moment, with `K` axes of length `N`.

# Related

  - [`weighted_comoment_cell`](@ref)
  - [`coskewness`](@ref)
  - [`cokurtosis`](@ref)
"""
function weighted_comoment(Y::MatNum, Xo::MatNum, msk::AbstractMatrix{Bool}, w::ObsWeights,
                           ::Val{K}) where {K}
    N = size(Y, 2)
    A = Array{eltype(Y)}(undef, ntuple(_ -> N, Val(K)))
    for c in CartesianIndices(A)
        t = Tuple(c)
        s = sort(t; rev = true)
        A[c] = if t == s
            weighted_comoment_cell(Y, Xo, msk, w, t)
        else
            A[CartesianIndex(s)]
        end
    end
    return A
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Reads the deviations, the valid entries and the admitted assets that a weighted higher-order available-case fit needs.

It is the weighted form of [`coverage_comoment_block`](@ref). It refuses a block in which no asset has an observation of positive weight, with [`assert_weighted_assets`](@ref). Each asset is centred on its weighted mean over its own valid observations, with [`weighted_coverage_centres`](@ref), and the moment algorithm then clips the deviations, with [`coverage_comoment_deviations`](@ref). The admission reads the observation count of each asset, as in the unweighted arm.

# Arguments

  - `alg`: The moment algorithm of the estimator.
  - `cvg`: The policy of the estimator.
  - $(arg_dict[:X])
  - `active_mask`: The active mask of the Asset Panel, or `nothing`.
  - $(arg_dict[:oow])
  - $(arg_dict[:dims])

# Returns

  - `(Xo, Y, msk, cmsk)::Tuple`: The oriented block, the deviations, the valid entries, and the admitted assets or `nothing`.

# Related

  - [`coverage_comoment_block`](@ref)
  - [`weighted_comoment`](@ref)
"""
function weighted_comoment_block(alg::AbstractMomentAlgorithm, cvg::CoveragePolicy,
                                 X::MatNum, active_mask::Option{<:AbstractMatrix{<:Bool}},
                                 w::ObsWeights, dims::Int)
    Xo, msk, _, active, stale = coverage_valid_block(X, active_mask, cvg.alg; dims = dims)
    assert_weighted_assets(Xo, msk, w)
    Y = coverage_comoment_deviations(alg, Xo, weighted_coverage_centres(Xo, msk, w))
    counts = CoverageCounts(vec(count(msk; dims = 1)), nothing, active, stale, nothing)
    return Xo, Y, msk, coverage_admission(cvg, counts, size(Xo, 1))
end
# The weighted method of the available-case arm of `coskewness`, whose docstring states its
# steps.
function coskewness(ske::Coskewness{<:Any, <:Any, <:Any, <:ObsWeights, <:CoveragePolicy},
                    X::MatNum; dims::Int = 1, mean = nothing,
                    active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
    assert_dims(dims)
    @argcheck(isnothing(mean),
              ArgumentError("an available-case coskewness centres each asset on that asset's own observations, so it cannot take a centre fitted over the whole window. Pass `mean = nothing`, or clear `cvg`."))
    Xo, Y, msk, cmsk = weighted_comoment_block(ske.alg, ske.cvg, X, active_mask, ske.w,
                                               dims)
    N = size(Xo, 2)
    cskew = reshape(weighted_comoment(Y, Xo, msk, ske.w, Val(3)), N, N^2)
    coverage_refuse_comoment!(cskew, cmsk, Val(:sk))
    return cskew, negative_spectral_coskewness(cskew, Xo, ske.mp)
end
# The weighted method of the available-case arm of `cokurtosis`, whose docstring states its
# steps.
function cokurtosis(kte::Cokurtosis{<:Any, <:Any, <:Any, <:ObsWeights, <:CoveragePolicy},
                    X::MatNum; dims::Int = 1, mean = nothing,
                    active_mask::Option{<:AbstractMatrix{<:Bool}} = nothing, kwargs...)
    assert_dims(dims)
    @argcheck(isnothing(mean),
              ArgumentError("an available-case cokurtosis centres each asset on that asset's own observations, so it cannot take a centre fitted over the whole window. Pass `mean = nothing`, or clear `cvg`."))
    Xo, Y, msk, cmsk = weighted_comoment_block(kte.alg, kte.cvg, X, active_mask, kte.w,
                                               dims)
    N = size(Xo, 2)
    ckurt = reshape(weighted_comoment(Y, Xo, msk, kte.w, Val(4)), N^2, N^2)
    coverage_refuse_comoment!(ckurt, cmsk, Val(:kt))
    matrix_processing_block!(kte.mp, ckurt, Xo)
    return ckurt
end
