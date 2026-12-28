"""
    observation_law(ce::StatsBase.CovarianceEstimator, X::MatNum; kwargs...) -> Num_VecNum
    observation_law(ce, state::AbstractPartialFitState = partial_fit_cache(ce);
                    kwargs...) -> Num_VecNum
    observation_law(ce, state::SampleBufferState; kwargs...) -> Num_VecNum

Return the Observation Law of the covariance of `ce`: the weights of its observations, or their number when the weights are equal.

[`effective_observation_count`](@ref) gives one number for the weights. Two samples with the same count and different weights have different spectra. A denoiser that reads the spectrum of a weighted sample, such as [`NonlinearShrinkage`](@ref), reads the weights. [`PortfolioOptimisersCovariance`](@ref) calls this function only for such a denoiser, as [`reads_observation_law`](@ref) states.

The scale of the weights and their order have no effect.

# Interfaces

An estimator that weights its observations adds a method of the batch form. It adds a method of the state form when it folds into a state that holds no observations. Each one takes `kwargs...`, as the methods of [`effective_observation_count`](@ref) do. An estimator with no method gives its effective number of observations. Its reader then takes the sample as that number of observations with equal weights, which is an approximation for an estimator that weights them.

# Algorithm

The method that Julia selects is the algorithm.

 1. On a covariance estimator with no method of its own, return its [`effective_observation_count`](@ref). An estimator whose statistic is not a weighted covariance, such as a rank correlation or a co-movement statistic, takes this step.
 2. On [`Covariance`](@ref) and [`GeneralCovariance`](@ref), return the observation weights, through [`observation_weight_law`](@ref). A [`Covariance`](@ref) with no weights reads its inner estimator.
 3. On [`ExpWeightedCovariance`](@ref), return the weights of [`exp_weighted_observation_law`](@ref) over the rows of `X`. On [`RegimeAdjustedExpWeightedCovariance`](@ref), do the same with the decay of its correlation.
 4. On [`WindowedCovariance`](@ref), apply the window and the weights of the wrapper. Return the law of the inner estimator over the rows that the window keeps.
 5. On [`PortfolioOptimisersCovariance`](@ref), [`CorrelationCovariance`](@ref), [`GeodesicShrinkageCovariance`](@ref), [`ThresholdedCovariance`](@ref), [`GraphicalLassoCovariance`](@ref) and [`ImpliedVolatility`](@ref), return the law of the inner estimator.
 6. With no data, read the state of `ce`. The exponentially weighted states return the weights of step 3 over the folded rows. A buffer reads the batch form over its rows. Every other state gives its count.

# Arguments

  - $(arg_dict[:ce])
  - `X`: The data matrix, of shape `observations × assets`.
  - `state`: The partial-fit state of `ce`.
  - `kwargs...`: The keywords of the batch fit, or of the read of the folded moment.

# Returns

  - `T::Num_VecNum`: The weights of the observations, or their effective number. It counts each row of `X`, also a row with a gap.

# Related

  - [`effective_observation_count`](@ref)
  - [`observation_weight_law`](@ref)
  - [`denoiser_observation_law`](@ref)
  - [`NonlinearShrinkage`](@ref)
"""
function observation_law(ce::StatsBase.CovarianceEstimator, X::MatNum; kwargs...)
    return effective_observation_count(ce, X; kwargs...)
end
function observation_law(ce::StatsBase.CovarianceEstimator,
                         state::AbstractPartialFitState = partial_fit_cache(ce); kwargs...)
    return effective_observation_count(ce, state; kwargs...)
end
# The read of a buffer refits over its rows, so the law reads the same keywords, as the count
# does.
function observation_law(ce::StatsBase.CovarianceEstimator, state::SampleBufferState;
                         kwargs...)
    return observation_law(ce, sample_buffer(state); sample_buffer_kwargs(state)...,
                           implied_volatility_buffer_kwargs(state)..., kwargs...)
end
# As in the count, `ce.w` replaces the weights of `ce.ce` when it is set.
function observation_law(ce::Covariance, X::MatNum; mean = nothing, active_mask = nothing,
                         kwargs...)
    return if isnothing(ce.w)
        observation_law(ce.ce, X; kwargs...)
    else
        observation_weight_law(get_observation_weights(ce.w, X; dims = 1, kwargs...),
                               size(X, 1))
    end
end
function observation_law(ce::GeneralCovariance, X::MatNum; mean = nothing, kwargs...)
    return observation_weight_law(get_observation_weights(ce.w, X; dims = 1, kwargs...),
                                  size(X, 1))
end
"""
    observation_weight_law(w::Nothing, T::Integer) -> Integer
    observation_weight_law(w::VecNum, T::Integer) -> VecNum

Return the Observation Law of a sample of `T` rows under the weights `w`.

# Algorithm

The method that Julia selects is the algorithm.

 1. With no weights, return `T`.
 2. Return a vector without change, also for frequency weights. The replicas of an observation are one row of the sample and not several independent rows, so they add no rank to the matrix. The spectrum is that of the rows with the weights `w`. [`observation_weight_count`](@ref) gives the sum of frequency weights, because it states a count and not a spectrum.

# Arguments

  - `w`: The resolved observation weights, or `nothing`.
  - `T`: The number of rows of the sample.

# Returns

  - `law::Num_VecNum`: The weights, or the number of observations with equal weights.

# Related

  - [`observation_law`](@ref)
  - [`observation_weight_count`](@ref)
"""
function observation_weight_law(::Nothing, T::Integer)
    return T
end
function observation_weight_law(w::VecNum, ::Integer)
    return w
end
"""
    denoiser_observation_law(mp, ce::StatsBase.CovarianceEstimator, args...;
                             kwargs...) -> Num_VecNum
    denoiser_observation_law(mp, w::VecNum, T::Integer) -> Num_VecNum

Return the weights of the observations when the denoiser of `mp` reads them, and the effective number of observations otherwise.

[`matrix_processing_reads_law`](@ref) states what the denoiser reads. The types alone decide it, so a denoiser that reads a count costs no vector of weights.

# Arguments

  - $(arg_dict[:mp])
  - $(arg_dict[:ce])
  - `args...`: The data matrix of a batch fit, or nothing to read the state of `ce`.
  - `w`: The resolved weights of a moment that is not a covariance.
  - `T`: The number of rows of the sample.
  - `kwargs...`: The keywords of the fit.

# Returns

  - `T::Num_VecNum`: The weights, or the effective number of observations.

# Related

  - [`observation_law`](@ref)
  - [`effective_observation_count`](@ref)
  - [`matrix_processing_reads_law`](@ref)
"""
function denoiser_observation_law(mp::AbstractMatrixProcessingEstimator,
                                  ce::StatsBase.CovarianceEstimator, args...; kwargs...)
    return if matrix_processing_reads_law(mp)
        observation_law(ce, args...; kwargs...)
    else
        effective_observation_count(ce, args...; kwargs...)
    end
end
function denoiser_observation_law(mp::AbstractMatrixProcessingEstimator, w::VecNum,
                                  T::Integer)
    return if matrix_processing_reads_law(mp)
        observation_weight_law(w, T)
    else
        observation_weight_count(w, T)
    end
end

public observation_law
