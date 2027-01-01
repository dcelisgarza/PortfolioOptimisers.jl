"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the asset view of a covariance estimator, which is the estimator unchanged.

This is the fallback of [`port_opt_view`](@ref) for a covariance estimator that defines no method of its own. A covariance estimator of `StatsBase` holds no field that is indexed by asset, so its view is the estimator itself.

# Arguments

  - $(arg_dict[:ce])
  - `::Any`: The asset indices. The method ignores them.
  - `args...`: More arguments. The method ignores them.

# Returns

  - `ce::StatsBase.CovarianceEstimator`: The original covariance estimator.

# Related

  - [`AbstractCovarianceEstimator`](@ref)
  - [`StatsBase.CovarianceEstimator`](https://juliastats.org/StatsBase.jl/stable/cov/)
"""
function port_opt_view(ce::StatsBase.CovarianceEstimator, ::Any,
                       args...)::StatsBase.CovarianceEstimator
    return ce
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all covariance estimator types.

Every concrete or abstract type that estimates a covariance matrix must subtype `AbstractCovarianceEstimator`.

# Interfaces

To implement a new covariance estimator, subtype `AbstractCovarianceEstimator`. Keep every parameter in a field of the struct, the observation weights among them. Then implement these methods:

## Covariance and correlation

  - `Statistics.cov(ce::AbstractCovarianceEstimator, X::MatNum; kwargs...) -> MatNum`: Estimates the covariance matrix.
  - `Statistics.cor(ce::AbstractCovarianceEstimator, X::MatNum; kwargs...) -> MatNum`: Estimates the correlation matrix.

### Arguments

  - $(arg_dict[:ce])
  - $(arg_dict[:X])
  - `kwargs...`: More keyword arguments, passed to the inner covariance estimator.

### Returns

  - $(ret_dict[:sigrho])

## Factory

  - `PortfolioOptimisers.factory(ce::AbstractCovarianceEstimator, w::PortfolioOptimisers.ObsWeights) -> AbstractCovarianceEstimator`: Builds a copy of the estimator that holds the new observation weights.

### Arguments

  - $(arg_dict[:ce])
  - $(arg_dict[:ow])

### Returns

  - $(ret_dict[:ce])

## `forecast_location` (optional)

  - `forecast_location(ce::AbstractCovarianceEstimator, X::MatNum; dims::Int = 1, kwargs...) -> VecNum`: Returns the location that the estimate is about, one entry for each asset.

The fallback returns the sample mean, so an estimator that centres on another vector adds the method. A covariance forecast evaluation reads the location. [`forecast_location`](@ref) states the full contract. A wrapper around another estimator also adds a method of [`robust_fit_keywords`](@ref).

# Examples

This example defines a minimal covariance estimator.

```jldoctest
julia> struct MyCovarianceEstimator{T1} <: PortfolioOptimisers.AbstractCovarianceEstimator
           w::T1
           function MyCovarianceEstimator(w::PortfolioOptimisers.Option{<:PortfolioOptimisers.ObsWeights})
               PortfolioOptimisers.assert_nonempty_nonneg_finite_val(w, :w)
               return new{typeof(w)}(w)
           end
       end

julia> function MyCovarianceEstimator(;
                                      w::PortfolioOptimisers.Option{<:PortfolioOptimisers.ObsWeights} = nothing)
           return MyCovarianceEstimator(w)
       end
MyCovarianceEstimator

julia> function PortfolioOptimisers.factory(::MyCovarianceEstimator,
                                            w::PortfolioOptimisers.ObsWeights)
           return MyCovarianceEstimator(; w = w)
       end

julia> function Statistics.cov(est::MyCovarianceEstimator, X::PortfolioOptimisers.MatNum;
                               dims::Int = 1, kwargs...)
           X = PortfolioOptimisers.dims_oriented(dims, X)
           w = ifelse(isnothing(est.w), StatsBase.fweights(fill(1.0, size(X, 1))), est.w)
           X = X .* w
           sigma = X' * X
           return sigma
       end

julia> function Statistics.cor(est::MyCovarianceEstimator, X::PortfolioOptimisers.MatNum;
                               dims::Int = 1, kwargs...)
           X = PortfolioOptimisers.dims_oriented(dims, X)
           w = isnothing(est.w) ? StatsBase.fweights(fill(1.0, size(X, 1))) : est.w
           X = X .* w
           sigma = X' * X
           d = LinearAlgebra.diag(sigma)
           StatsBase.cov2cor!(sigma, sqrt.(d))
           return sigma
       end

julia> cov(MyCovarianceEstimator(), [1.0 2.0; 0.3 0.7; 0.5 1.1])
2×2 Matrix{Float64}:
 1.34  2.76
 2.76  5.7

julia> cor(MyCovarianceEstimator(), [1.0 2.0; 0.3 0.7; 0.5 1.1])
2×2 Matrix{Float64}:
 1.0       0.998664
 0.998664  1.0

julia> PortfolioOptimisers.factory(MyCovarianceEstimator(), StatsBase.Weights([1, 2, 3]))
MyCovarianceEstimator
  w ┴ StatsBase.Weights{Int64, Int64, Vector{Int64}}: [1, 2, 3]
```

# Related

  - [`StatsBase.CovarianceEstimator`](https://juliastats.org/StatsBase.jl/stable/cov/)
  - [`AbstractDeviationForm`](@ref)
  - [`forecast_location`](@ref)
  - [`robust_fit_keywords`](@ref)
"""
abstract type AbstractCovarianceEstimator <: StatsBase.CovarianceEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all variance estimator types.

Every concrete or abstract type that estimates a variance must subtype `AbstractVarianceEstimator`.

# Interfaces

To implement a new variance estimator, subtype `AbstractVarianceEstimator`. Keep every parameter in a field of the struct, the observation weights among them. Then implement these methods:

## Variance and standard deviation

  - `Statistics.var(ve::AbstractVarianceEstimator, X::MatNum; dims::Int = 1, kwargs...) -> ArrNum`: Estimates the variance of each asset, with the shape of `Statistics.var(X; dims = dims)`.
  - `Statistics.std(ve::AbstractVarianceEstimator, X::MatNum; dims::Int = 1, kwargs...) -> ArrNum`: Estimates the standard deviation of each asset, with the same shape.
  - `Statistics.var(ve::AbstractVarianceEstimator, X::VecNum; kwargs...) -> Number`: Estimates the variance of the vector.
  - `Statistics.std(ve::AbstractVarianceEstimator, X::VecNum; kwargs...) -> Number`: Estimates the standard deviation of the vector.

### Arguments

  - $(arg_dict[:ve])

  - `X`

      + $(arg_dict[:X])
      + $(arg_dict[:Xv])

  - `kwargs...`: More keyword arguments, passed to the expected returns estimator.

### Returns

  - $(arg_dict[:X])

      + $(ret_dict[:stdvar])

  - $(arg_dict[:Xv])

      + $(ret_dict[:stdvarnum])

## Covariance and correlation

`Statistics.cov(ve::AbstractVarianceEstimator, X::MatNum; kwargs...)` and `Statistics.cor(ve::AbstractVarianceEstimator, X::MatNum; kwargs...)` always throw a `MethodError`. A variance estimator computes one marginal variance for each asset and no relation between two assets, so it cannot compute either matrix.

A slot of the library that calls `cov` or `cor` refuses a variance estimator in its constructor, with the `ArgumentError` of `assert_covariance_estimator`. A slot that calls only `var` or `std` accepts one. When such a slot reads a matrix alone, it accepts every `StatsBase.CovarianceEstimator`, also one of another package, and calls it through `library_covariance_estimator`. When it reads the variance of one vector, it accepts an `AbstractVarianceEstimator` alone, because a covariance estimator has no vector form. The slots of the risk measures, and the slot of [`WindowedVariance`](@ref), are such slots. [`WindowedCovariance`](@ref) holds a covariance estimator.

## Factory

  - `PortfolioOptimisers.factory(ve::AbstractVarianceEstimator, w::PortfolioOptimisers.ObsWeights) -> AbstractVarianceEstimator`: Builds a copy of the estimator that holds the new observation weights.

### Arguments

  - $(arg_dict[:ve])
  - $(arg_dict[:ow])

### Returns

  - $(ret_dict[:ve])

## `forecast_location` (optional)

  - `forecast_location(ve::AbstractVarianceEstimator, X::MatNum; dims::Int = 1, kwargs...) -> VecNum`: Returns the location that the estimate is about, one entry for each asset.

The fallback returns the sample mean, so an estimator that centres on another vector adds the method. A covariance forecast evaluation reads the location. [`forecast_location`](@ref) states the full contract. A wrapper around another estimator also adds a method of [`robust_fit_keywords`](@ref).

# Examples

This example defines a minimal variance estimator.

```jldoctest
julia> struct MyVarianceEstimator{T1} <: PortfolioOptimisers.AbstractVarianceEstimator
           w::T1
           function MyVarianceEstimator(w::PortfolioOptimisers.Option{<:PortfolioOptimisers.ObsWeights})
               PortfolioOptimisers.assert_nonempty_nonneg_finite_val(w, :w)
               return new{typeof(w)}(w)
           end
       end

julia> function MyVarianceEstimator(;
                                    w::PortfolioOptimisers.Option{<:PortfolioOptimisers.ObsWeights} = nothing)
           return MyVarianceEstimator(w)
       end
MyVarianceEstimator

julia> function PortfolioOptimisers.factory(::MyVarianceEstimator,
                                            w::PortfolioOptimisers.ObsWeights)
           return MyVarianceEstimator(; w = w)
       end

julia> function Statistics.var(est::MyVarianceEstimator, X::PortfolioOptimisers.MatNum;
                               dims::Int = 1, kwargs...)
           X = PortfolioOptimisers.dims_oriented(dims, X)
           w = isnothing(est.w) ? StatsBase.fweights(fill(1.0, size(X, 1))) : est.w
           X = X .* w
           sigma = LinearAlgebra.diag(X' * X)
           return isone(dims) ? reshape(sigma, 1, :) : reshape(sigma, :, 1)
       end

julia> function Statistics.std(est::MyVarianceEstimator, X::PortfolioOptimisers.MatNum;
                               dims::Int = 1, kwargs...)
           X = PortfolioOptimisers.dims_oriented(dims, X)
           w = isnothing(est.w) ? StatsBase.fweights(fill(1.0, size(X, 1))) : est.w
           X = X .* w
           sigma = sqrt.(LinearAlgebra.diag(X' * X))
           return isone(dims) ? reshape(sigma, 1, :) : reshape(sigma, :, 1)
       end

julia> function Statistics.var(est::MyVarianceEstimator, X::PortfolioOptimisers.VecNum; kwargs...)
           w = isnothing(est.w) ? StatsBase.fweights(fill(1.0, size(X, 1))) : est.w
           X = X .* w
           return sum(abs2, X)
       end

julia> function Statistics.std(est::MyVarianceEstimator, X::PortfolioOptimisers.VecNum; kwargs...)
           w = isnothing(est.w) ? StatsBase.fweights(fill(1.0, size(X, 1))) : est.w
           X = X .* w
           return sqrt(sum(abs2, X))
       end

julia> var(MyVarianceEstimator(), [1.0 2.0; 0.3 0.7; 0.5 1.1])
1×2 Matrix{Float64}:
 1.34  5.7

julia> std(MyVarianceEstimator(), [1.0 2.0; 0.3 0.7; 0.5 1.1])
1×2 Matrix{Float64}:
 1.15758  2.38747

julia> var(MyVarianceEstimator(), [1.0 0.3 0.5; 2.0 0.7 1.1]; dims = 2)
2×1 Matrix{Float64}:
 1.34
 5.7

julia> var(MyVarianceEstimator(), [1.0, 0.3, 0.5])
1.34

julia> PortfolioOptimisers.factory(MyVarianceEstimator(), StatsBase.Weights([1, 2, 3]))
MyVarianceEstimator
  w ┴ StatsBase.Weights{Int64, Int64, Vector{Int64}}: [1, 2, 3]
```

# Related

  - [`AbstractCovarianceEstimator`](@ref)
  - [`Statistics.cov(ve::AbstractVarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
  - [`Statistics.cor(ve::AbstractVarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
  - [`forecast_location`](@ref)
  - [`robust_fit_keywords`](@ref)
"""
abstract type AbstractVarianceEstimator <: AbstractCovarianceEstimator end
"""
    assert_covariance_estimator(ce, name::Symbol) -> nothing
    assert_covariance_estimator(ce::AbstractVarianceEstimator, name::Symbol)

Refuses a variance estimator in a slot that calls `Statistics.cov` or `Statistics.cor`.

[`AbstractVarianceEstimator`](@ref) subtypes [`AbstractCovarianceEstimator`](@ref), so a field bound to `StatsBase.CovarianceEstimator` accepts it. But a variance estimator computes one marginal variance for each asset and no relation between two assets, and its `cov` and `cor` throw a `MethodError`. The configuration alone decides that every call of the slot fails. So the inner constructor of each such slot calls this function, and the refusal comes at the construction.

A slot that calls only `Statistics.var` or `Statistics.std` does not call this function, because a variance estimator is the estimator that it reads.

# Algorithm

The method that Julia selects is the algorithm.

 1. Every value that is not an [`AbstractVarianceEstimator`](@ref) passes. A covariance estimator, a matrix and `nothing` are examples.
 2. An [`AbstractVarianceEstimator`](@ref) raises an `ArgumentError`.

# Arguments

  - `ce`: The value of the slot.
  - `name`: The name of the slot, for the error message.

# Validation

  - `ce` is not an [`AbstractVarianceEstimator`](@ref). Otherwise, the function raises an `ArgumentError` that names the slot and the type of `ce`.

# Returns

  - `nothing`.

# Related

  - [`AbstractVarianceEstimator`](@ref)
  - [`Statistics.cov(ve::AbstractVarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
  - [`Statistics.cor(ve::AbstractVarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
"""
function assert_covariance_estimator(::Any, ::Symbol)
    return nothing
end
function assert_covariance_estimator(ce::AbstractVarianceEstimator, name::Symbol)
    return throw(ArgumentError("`$(name)` needs a covariance estimator, and `$(nameof(typeof(ce)))` is a variance estimator. A variance estimator computes one marginal variance for each asset and no relation between two assets, so it has no `cov` or `cor`. Use a covariance estimator, for example `Covariance()`."))
end
@define_pretty_show(AbstractCovarianceEstimator)
"""
    buffer_refit(f, ce::AbstractCovarianceEstimator, state::SampleBufferState, pnl::Nothing;
                 kwargs...)
    buffer_refit(f, ce::AbstractCovarianceEstimator, state::SampleBufferState,
                 pnl::AssetPanel; kwargs...)

Run the batch verb of a covariance estimator over the rows of its buffer.

When the buffer records Panel Fields, the verb reads the Asset Panel of these rows too.

# Algorithm

The method that Julia selects is the algorithm.

 1. `pnl` is `nothing`: call `f` on the rows, with the masks of [`sample_buffer_kwargs`](@ref) as keywords.
 2. `pnl` is an Asset Panel: call `f` on the rows and `pnl`, which holds the masks.

Both give the implied volatilities of [`implied_volatility_buffer_kwargs`](@ref).

# Arguments

  - `f`: The batch verb, `Statistics.cov`, `Statistics.cor` or [`graphical_lasso`](@ref).
  - $(arg_dict[:ce])
  - `state`: The buffer to read.
  - `pnl`: The panel of [`sample_buffer_panel`](@ref), or `nothing`.
  - `kwargs...`: More keyword arguments, passed to the batch verb.

# Returns

  - `val`: The answer of `f`.

# Related

  - [`SampleBufferState`](@ref)
  - [`sample_buffer_panel`](@ref)
  - [`reads_panel_fields`](@ref)
"""
function buffer_refit(f::F, ce::AbstractCovarianceEstimator, state::SampleBufferState,
                      ::Nothing; kwargs...) where {F}
    return f(ce, sample_buffer(state); sample_buffer_kwargs(state)...,
             implied_volatility_buffer_kwargs(state)..., kwargs...)
end
function buffer_refit(f::F, ce::AbstractCovarianceEstimator, state::SampleBufferState,
                      pnl::AssetPanel; kwargs...) where {F}
    return f(ce, sample_buffer(state), pnl; implied_volatility_buffer_kwargs(state)...,
             kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes a covariance matrix from the observations of a [`SampleBufferState`](@ref) with the batch verb.

An estimator in an [`Online`](@ref) wrapper holds a refit Sample Buffer and not a family state, so it has no exact fold. Its estimate is the batch fit over the rows of the buffer. An uncapped buffer holds every observation folded so far, and a capped buffer holds the last `max_history` of them.

The method does no [`assert_partial_fittable`](@ref) check of its own. The batch verb accepts configurations that an incremental fold refuses, and the wrapper gives a caller access to them.

The buffer also keeps the masks of each observation that it folded. The method gives them to the batch verb, so a wrapped estimator under a [`CoveragePolicy`](@ref) returns the same value as an unwrapped one. The buffer keeps the implied volatilities and the `ivpa` of each fold too, so a wrapped [`ImpliedVolatility`](@ref) reads its surface over the same rows. An estimator that reads Panel Fields, as [`reads_panel_fields`](@ref) answers, gets the panel of the rows, see [`buffer_refit`](@ref).

# Arguments

  - $(arg_dict[:ce])
  - `state`: The buffer to read.
  - `kwargs...`: More keyword arguments, passed to the batch verb. `strict` is one of them.

# Returns

  - `sigma::MatNum`: Covariance matrix of the observations the buffer holds.

# Related

  - [`SampleBufferState`](@ref)
  - [`Online`](@ref)
  - [`sample_buffer`](@ref)
  - [`partial_fit!`](@ref)
"""
function Statistics.cov(ce::AbstractCovarianceEstimator, state::SampleBufferState;
                        kwargs...)
    return buffer_refit(Statistics.cov, ce, state, sample_buffer_panel(state); kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes a correlation matrix from the observations of a [`SampleBufferState`](@ref) with the batch verb.

An estimator in an [`Online`](@ref) wrapper holds a refit Sample Buffer and not a family state, so it has no exact fold. Its estimate is the batch fit over the rows of the buffer. An uncapped buffer holds every observation folded so far, and a capped buffer holds the last `max_history` of them.

The method does no [`assert_partial_fittable`](@ref) check of its own. The batch verb accepts configurations that an incremental fold refuses, and the wrapper gives a caller access to them.

The buffer also keeps the masks of each observation that it folded. The method gives them to the batch verb, so a wrapped estimator under a [`CoveragePolicy`](@ref) returns the same value as an unwrapped one. The buffer keeps the implied volatilities and the `ivpa` of each fold too, so a wrapped [`ImpliedVolatility`](@ref) reads its surface over the same rows. An estimator that reads Panel Fields, as [`reads_panel_fields`](@ref) answers, gets the panel of the rows, see [`buffer_refit`](@ref).

# Arguments

  - $(arg_dict[:ce])
  - `state`: The buffer to read.
  - `kwargs...`: More keyword arguments, passed to the batch verb. `strict` is one of them.

# Returns

  - `rho::MatNum`: Correlation matrix of the observations the buffer holds.

# Related

  - [`SampleBufferState`](@ref)
  - [`Online`](@ref)
  - [`sample_buffer`](@ref)
  - [`partial_fit!`](@ref)
"""
function Statistics.cor(ce::AbstractCovarianceEstimator, state::SampleBufferState;
                        kwargs...)
    return buffer_refit(Statistics.cor, ce, state, sample_buffer_panel(state); kwargs...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the variance of each asset from the observations of a [`SampleBufferState`](@ref) with the batch verb.

An estimator in an [`Online`](@ref) wrapper holds a refit Sample Buffer and not a family state, so it has no exact fold. Its estimate is the batch fit over the rows of the buffer. An uncapped buffer holds every observation folded so far, and a capped buffer holds the last `max_history` of them.

The method does no [`assert_partial_fittable`](@ref) check of its own. The batch verb accepts configurations that an incremental fold refuses, and the wrapper gives a caller access to them.

The buffer also keeps the masks of each observation that it folded. The method gives them to the batch verb, so a wrapped estimator under a [`CoveragePolicy`](@ref) returns the same value as an unwrapped one.

# Arguments

  - $(arg_dict[:ve])
  - `state`: The buffer to read.

# Returns

  - `sigma2::ArrNum`: Variance of the observations the buffer holds, `1 × assets`.

# Related

  - [`SampleBufferState`](@ref)
  - [`Online`](@ref)
  - [`sample_buffer`](@ref)
  - [`partial_fit!`](@ref)
"""
function Statistics.var(ve::AbstractVarianceEstimator, state::SampleBufferState)
    return Statistics.var(ve, sample_buffer(state); sample_buffer_kwargs(state)...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the standard deviation of each asset from the observations of a [`SampleBufferState`](@ref) with the batch verb.

An estimator in an [`Online`](@ref) wrapper holds a refit Sample Buffer and not a family state, so it has no exact fold. Its estimate is the batch fit over the rows of the buffer. An uncapped buffer holds every observation folded so far, and a capped buffer holds the last `max_history` of them.

The method does no [`assert_partial_fittable`](@ref) check of its own. The batch verb accepts configurations that an incremental fold refuses, and the wrapper gives a caller access to them.

The buffer also keeps the masks of each observation that it folded. The method gives them to the batch verb, so a wrapped estimator under a [`CoveragePolicy`](@ref) returns the same value as an unwrapped one.

# Arguments

  - $(arg_dict[:ve])
  - `state`: The buffer to read.

# Returns

  - `sigma::ArrNum`: Standard deviation of the observations the buffer holds, `1 × assets`.

# Related

  - [`SampleBufferState`](@ref)
  - [`Online`](@ref)
  - [`sample_buffer`](@ref)
  - [`partial_fit!`](@ref)
"""
function Statistics.std(ve::AbstractVarianceEstimator, state::SampleBufferState)
    return Statistics.std(ve, sample_buffer(state); sample_buffer_kwargs(state)...)
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all expected returns estimator types.

Every concrete or abstract type that estimates expected returns must subtype `AbstractExpectedReturnsEstimator`.

# Interfaces

To implement a new expected returns estimator, subtype `AbstractExpectedReturnsEstimator`. Keep every parameter in a field of the struct, the observation weights among them. Then implement these methods:

## Expected returns

  - `Statistics.mean(me::AbstractExpectedReturnsEstimator, X::MatNum; kwargs...) -> ArrNum`: Estimates the expected returns.

### Arguments

  - $(arg_dict[:me])
  - $(arg_dict[:X])
  - `kwargs...`: More keyword arguments for the estimator.

### Returns

  - $(ret_dict[:mu])

## Factory

  - `PortfolioOptimisers.factory(me::AbstractExpectedReturnsEstimator, w::PortfolioOptimisers.ObsWeights) -> AbstractExpectedReturnsEstimator`: Builds a copy of the estimator that holds the new observation weights.

### Arguments

  - $(arg_dict[:me])
  - $(arg_dict[:ow])

### Returns

  - $(ret_dict[:me])

# Examples

```jldoctest
julia> struct MyExpectedReturnsEstimator{T1} <:
              PortfolioOptimisers.AbstractExpectedReturnsEstimator
           w::T1
           function MyExpectedReturnsEstimator(w::PortfolioOptimisers.Option{<:PortfolioOptimisers.ObsWeights})
               PortfolioOptimisers.assert_nonempty_nonneg_finite_val(w, :w)
               return new{typeof(w)}(w)
           end
       end

julia> function MyExpectedReturnsEstimator(;
                                           w::PortfolioOptimisers.Option{<:PortfolioOptimisers.ObsWeights} = nothing)
           return MyExpectedReturnsEstimator(w)
       end
MyExpectedReturnsEstimator

julia> function PortfolioOptimisers.factory(::MyExpectedReturnsEstimator,
                                            w::PortfolioOptimisers.ObsWeights)
           return MyExpectedReturnsEstimator(; w = w)
       end

julia> function Statistics.mean(est::MyExpectedReturnsEstimator, X::PortfolioOptimisers.MatNum;
                                dims::Int = 1, kwargs...)
           X = PortfolioOptimisers.dims_oriented(dims, X)
           w = isnothing(est.w) ? fill(one(eltype(X)), size(X, 1)) : est.w
           X = X .* w
           mu = sum(X; dims = 1) / sum(w)
           return isone(dims) ? reshape(mu, 1, :) : reshape(mu, :, 1)
       end

julia> mean(MyExpectedReturnsEstimator(), [1.0 2.0; 0.3 0.7; 0.5 1.1]; dims = 2)
3×1 Matrix{Float64}:
 1.5
 0.5
 0.8

julia> PortfolioOptimisers.factory(MyExpectedReturnsEstimator(), StatsBase.Weights([1, 2, 3]))
MyExpectedReturnsEstimator
  w ┴ StatsBase.Weights{Int64, Int64, Vector{Int64}}: [1, 2, 3]
```

# Related

  - [`AbstractEstimator`](@ref)
  - [`AbstractExpectedReturnsAlgorithm`](@ref)
"""
abstract type AbstractExpectedReturnsEstimator <: AbstractEstimator end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Computes the expected returns from the observations of a [`SampleBufferState`](@ref) with the batch verb.

An estimator in an [`Online`](@ref) wrapper holds a refit Sample Buffer and not a family state, so it has no exact fold. Its estimate is the batch fit over the rows of the buffer. An uncapped buffer holds every observation folded so far, and a capped buffer holds the last `max_history` of them.

The method does no [`assert_partial_fittable`](@ref) check of its own. The batch verb accepts configurations that an incremental fold refuses, and the wrapper gives a caller access to them.

The buffer also keeps the masks of each observation that it folded. The method gives them to the batch verb, so a wrapped estimator under a [`CoveragePolicy`](@ref) returns the same value as an unwrapped one.

# Arguments

  - $(arg_dict[:me])
  - `state`: The buffer to read.

# Returns

  - `mu::MatNum`: Expected returns of the observations the buffer holds, `1 × assets`.

# Related

  - [`SampleBufferState`](@ref)
  - [`Online`](@ref)
  - [`sample_buffer`](@ref)
  - [`partial_fit!`](@ref)
"""
function Statistics.mean(me::AbstractExpectedReturnsEstimator, state::SampleBufferState)
    return Statistics.mean(me, sample_buffer(state); sample_buffer_kwargs(state)...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the asset view of an expected returns estimator, which is the estimator unchanged.

This is the fallback of [`port_opt_view`](@ref) for an expected returns estimator that defines no method of its own. An estimator that holds a field indexed by asset needs a method of its own.

# Arguments

  - $(arg_dict[:me])
  - `::Any`: The asset indices. The method ignores them.
  - `args...`: More arguments. The method ignores them.

# Returns

  - `me::AbstractExpectedReturnsEstimator`: The original expected returns estimator.

# Related

  - [`AbstractExpectedReturnsEstimator`](@ref)
"""
function port_opt_view(me::AbstractExpectedReturnsEstimator, ::Any,
                       args...)::AbstractExpectedReturnsEstimator
    return me
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all Return Forecast Estimator types.

A Return Forecast Estimator makes a Return Forecast. A Return Forecast is the part of the expected return of an asset that the factor mean does not hold. The caller gives it, or the estimator fits it from Descriptors.

The estimator reads an Asset Panel and a fitted [`CrossSectionalFactorModel`](@ref). It implements [`return_forecast`](@ref) and never `mean(me, X)`. A Return Forecast Estimator is not an expected returns estimator. The two families have separate roots, so no `me` field accepts a Return Forecast Estimator.

Every concrete type that makes a Return Forecast must subtype `AbstractReturnForecastEstimator`.

# Interfaces

To implement a new concrete type, subtype `AbstractReturnForecastEstimator` and implement these methods:

## `return_forecast`

  - [`return_forecast(rfe::AbstractReturnForecastEstimator, rd::ReturnsResult, csfm::CrossSectionalFactorModel, cre = nothing)`](@ref return_forecast): Computes the Return Forecast from `rd` and the fitted factor model.

### Arguments

  - `rfe`: The concrete subtype instance.
  - `rd`: The returns result that carries the Asset Panel.
  - `csfm`: The fitted factor-model block.
  - `cre`: The regression that the Orthogonal Forecast Fit gives the member, as [`orthogonal_forecast_regression`](@ref) answers, or `nothing`. A member that reads no regression takes `cre::Nothing = nothing`.

### Returns

  - `rf::AbstractReturnForecastResult`: The member's own Result.

## `reads_timestamps` (optional)

  - `reads_timestamps(rfe::MyReturnForecastEstimator) -> Bool`: Returns `true` when the member reads the timestamps `rd.ts`.

A [`CrossSectionalFactorPrior`](@ref) then gives `rd` its timestamps, in the batch fit and in the online step. The fallback returns `false`, and the member receives `rd.ts = nothing`. A member that holds another Return Forecast Estimator returns the answer of that estimator.

# Related

  - [`AbstractEstimator`](@ref)
  - [`AbstractReturnForecastResult`](@ref)
  - [`return_forecast`](@ref)
  - [`reads_timestamps`](@ref)
  - [`CustomValueReturnForecast`](@ref)
  - [`FixedWeightedReturnForecast`](@ref)
  - [`DescriptorScores`](@ref)
"""
abstract type AbstractReturnForecastEstimator <: AbstractEstimator end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all Return Forecast Result types.

Each member of the Return Forecast family has its own fitted state, so each returns its own Result type. Every one of these Result types has these two fields:

  - `mu`: The latest Return Forecast in return units, with one entry for each asset of the Coverage Universe. It is `NaN` for an asset that the member gives no forecast for.
  - `hist`: The history of the Return Forecast in return units, `observations × assets`. It is `nothing` for a member that computes no history.

A consumer can read these two fields from any member. It reads the other fields of a member only when it knows the type of that member.

# Related

  - [`AbstractResult`](@ref)
  - [`AbstractReturnForecastEstimator`](@ref)
  - [`return_forecast`](@ref)
  - [`CustomValueReturnForecastResult`](@ref)
  - [`FixedWeightedReturnForecastResult`](@ref)
"""
abstract type AbstractReturnForecastResult <: AbstractResult end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for all expected returns algorithm types.

Every concrete or abstract type that is an algorithm of an expected returns estimator must subtype `AbstractExpectedReturnsAlgorithm`.

# Interfaces

A subtype needs no method of its own. An expected returns estimator holds the algorithm in a field and dispatches on its type. Define the methods on the expected returns estimator that uses the algorithm.

# Related

  - [`AbstractAlgorithm`](@ref)
  - [`AbstractExpectedReturnsEstimator`](@ref)
  - [`AbstractShrunkExpectedReturnsAlgorithm`](@ref)
  - [`AbstractShrunkExpectedReturnsTarget`](@ref)
"""
abstract type AbstractExpectedReturnsAlgorithm <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Returns the asset view of an expected returns algorithm, which is the algorithm unchanged.

This is the fallback of [`port_opt_view`](@ref) for an expected returns algorithm that defines no method of its own.

# Arguments

  - `alg`: The expected returns algorithm.
  - `::Any`: The asset indices. The method ignores them.
  - `args...`: More arguments. The method ignores them.

# Returns

  - `alg::AbstractExpectedReturnsAlgorithm`: The original expected returns algorithm.

# Related

  - [`AbstractExpectedReturnsAlgorithm`](@ref)
"""
function port_opt_view(alg::AbstractExpectedReturnsAlgorithm, ::Any,
                       args...)::AbstractExpectedReturnsAlgorithm
    return alg
end
"""
$(DocStringExtensions.TYPEDEF)

Abstract supertype for the forms of the deviations of a moment from its target.

The family holds two forms. [`FullDeviation`](@ref) keeps every deviation, and [`DownsideDeviation`](@ref) keeps the deviations below the target. A moment estimator or a moment risk measure bounds its `deviation` field to this type, and it implements each form. So the bound refuses in the constructor an algorithm that the verbs do not implement.

An algorithm that selects something other than a form of the deviations is not a member. The Gerber, Smyth-Broby and Gerber IQ algorithms and the shrinkage targets are orthogonal to the two forms, so they subtype [`AbstractAlgorithm`](@ref) directly.

# Interfaces

A form holds no data, and no verb takes it alone. A moment estimator holds the form in its `deviation` field, and each verb of the estimator dispatches on the type of that field. So a new form needs a method of each verb of every type that bounds `deviation` to `AbstractDeviationForm`, and a method of `coverage_comoment_deviations`.

# Related

  - [`AbstractAlgorithm`](@ref)
  - [`AbstractCovarianceEstimator`](@ref)
  - [`FullDeviation`](@ref)
  - [`DownsideDeviation`](@ref)
"""
abstract type AbstractDeviationForm <: AbstractAlgorithm end
"""
$(DocStringExtensions.TYPEDEF)

Keeps every deviation from the target, so the moment is two-sided.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{D} &= \\boldsymbol{X} - t
\\end{align}
```

Where:

  - $(math_dict[:Xv])
  - $(math_dict[:tgt])

# Constructors

    FullDeviation() -> FullDeviation

# Examples

```jldoctest
julia> FullDeviation()
FullDeviation()
```

# Related

  - [`AbstractDeviationForm`](@ref)
  - [`DownsideDeviation`](@ref)
"""
struct FullDeviation <: AbstractDeviationForm end
"""
$(DocStringExtensions.TYPEDEF)

Clips every deviation above the target to zero, so the moment measures only the downside.

The type selects the deviations that a moment reads, at every order. It is not the number that is also named the downside deviation, the square root of the second lower moment.

# Mathematical definition

```math
\\begin{align}
\\boldsymbol{D} &= \\min\\left(\\boldsymbol{X} - t,\\, 0\\right)
\\end{align}
```

Where:

  - $(math_dict[:Xv])
  - $(math_dict[:tgt])

# Constructors

    DownsideDeviation() -> DownsideDeviation

# Examples

```jldoctest
julia> DownsideDeviation()
DownsideDeviation()
```

# Related

  - [`AbstractDeviationForm`](@ref)
  - [`FullDeviation`](@ref)
"""
struct DownsideDeviation <: AbstractDeviationForm end
"""
    coverage_comoment_deviations(alg::FullDeviation, Xo::MatNum, mu::VecNum) -> MatNum
    coverage_comoment_deviations(alg::DownsideDeviation, Xo::MatNum, mu::VecNum) -> MatNum

Centres an available-case block on the mean of each asset, and clips the deviations when the moment algorithm is a semi-moment.

The two moment algorithms change only this step of a higher-order available-case fit, so [`coverage_comoment_block`](@ref) has one body for both. [`FullDeviation`](@ref) keeps every deviation, and [`DownsideDeviation`](@ref) clips every positive deviation to zero. The plain path without a Coverage Policy does the same.

# Arguments

  - `alg`: Moment algorithm of the estimator.
  - `Xo`: The oriented block, `observations × assets`, whose invalid entries are still non-finite.
  - `mu`: Each asset's available-case mean, over its own finite and active observations.

# Returns

  - `Y::MatNum`: The deviations, non-finite wherever `Xo` is.

# Related

  - [`coverage_comoment_block`](@ref)
  - [`FullDeviation`](@ref)
  - [`DownsideDeviation`](@ref)
"""
function coverage_comoment_deviations(::FullDeviation, Xo::MatNum, mu::VecNum)
    return Xo .- transpose(mu)
end
function coverage_comoment_deviations(::DownsideDeviation, Xo::MatNum, mu::VecNum)
    return min.(Xo .- transpose(mu), zero(eltype(mu)))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Builds the pairwise expansions and the admission mask a higher-order available-case fit reads.

The available-case arms of [`coskewness`](@ref) and of [`cokurtosis`](@ref) both call this function. The third and the fourth co-moment differ only in the pair of expansions that they multiply. This function returns both expansions, and each order takes its own product. Neither order folds, so the function reads the whole block and keeps no state.

The function centres the deviations on the available-case mean of each asset, and then sets the invalid entries to zero. After this step, an observation at which an asset has no quote adds nothing to the numerator or to the denominator of a cell of that asset. The mask expansion `zc` is the same product over the mask, so the denominator of a cell is the number of observations at which every asset of that cell is valid.

# Algorithm

 1. Read the valid entries, the per-asset available-case mean and the per-asset bookkeeping of the block with [`coverage_valid_block`](@ref).
 2. Centre and clip the block with [`coverage_comoment_deviations`](@ref), and zero the invalid entries.
 3. Take the valid mask as integers, `Mi`.
 4. Build the pairwise expansions `z` of the deviations and `zc` of the mask, both `observations × assets²`.
 5. Admit the assets with [`coverage_admission`](@ref), against each asset's own observation count.

# Arguments

  - `alg`: Moment algorithm of the estimator.
  - `cvg`: The policy the estimator carries.
  - `X`: Data matrix.
  - `amsk`: The active mask of the Asset Panel over the window, or `nothing`.
  - $(arg_dict[:dims])

# Returns

  - `(Xo, Y, Mi, z, zc, cmsk)::Tuple`: The oriented block, the zeroed deviations, the valid mask as integers, the pairwise expansion of each, and the admitted assets or `nothing`.

# Related

  - [`coverage_comoment_deviations`](@ref)
  - [`coverage_valid_block`](@ref)
  - [`coverage_admission`](@ref)
  - [`coskewness`](@ref)
  - [`cokurtosis`](@ref)
"""
function coverage_comoment_block(alg::AbstractDeviationForm, cvg::CoveragePolicy, X::MatNum,
                                 amsk::Option{<:AbstractMatrix{<:Bool}}, dims::Int)
    Xo, msk, mu, active, stale = coverage_valid_block(X, amsk, cvg.delist; dims = dims)
    Y = coverage_comoment_deviations(alg, Xo, mu)
    Y[.!msk] .= zero(eltype(Y))
    Mi = Int.(msk)
    o = transpose(ones(Int, size(Xo, 2)))
    z = kron(o, Y) ⊙ kron(Y, o)
    zc = kron(o, Mi) ⊙ kron(Mi, o)
    counts = CoverageCounts(vec(sum(Mi; dims = 1)), nothing, active, stale, nothing)
    return Xo, Y, Mi, z, zc, coverage_admission(cvg, counts, size(Xo, 1))
end
"""
    Statistics.cov(ce::AbstractCovarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)

Computes the covariance matrix from the correlation matrix of the estimator and the standard deviations of its variance estimator `ce.ve`.

With this fallback, a covariance estimator that computes a correlation needs only its own [`Statistics.cor`](https://juliastats.org/StatsBase.jl/stable/cov/) method. The fallback scales the correlation matrix by the standard deviations from `std(ce.ve, X)`. It calls `ce.ve` through [`library_covariance_estimator`](@ref), so `ce.ve` can be a covariance estimator of another package. An estimator whose covariance is not a scaled correlation defines its own method. [`ImpliedVolatility`](@ref) is one such estimator.

# Mathematical definition

```math
\\begin{align}
\\hat{\\mathbf{\\Sigma}}_{ij} &= \\hat{\\rho}_{ij}\\,\\hat{\\sigma}_i\\,\\hat{\\sigma}_j\\,.
\\end{align}
```

Where:

  - $(math_dict[:Sigma_hat])
  - ``\\hat{\\rho}_{ij}``: Correlation between assets ``i`` and ``j``.
  - ``\\hat{\\sigma}_i``: Standard deviation of asset ``i``.

# Algorithm

 1. Estimate the correlation matrix with `Statistics.cor(ce, X)`.
 2. Estimate the marginal standard deviations with `Statistics.std(library_covariance_estimator(ce.ve), X)`.
 3. Scale the correlation matrix into a covariance matrix with [`cor2cov_zero!`](@ref), which gives a constant asset a zero row and column. The call writes in place, over the matrix that step 1 returned.

# Arguments

  - $(arg_dict[:ce])
  - $(arg_dict[:X])
  - $(arg_dict[:dims])
  - `kwargs...`: More keyword arguments, passed to `cor` and to the variance estimator.

# Returns

  - $(ret_dict[:sigma])

# Related

  - [`AbstractCovarianceEstimator`](@ref)
  - [`var(ce::AbstractCovarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
  - [`std(ce::AbstractCovarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
"""
function Statistics.cov(ce::AbstractCovarianceEstimator, X::MatNum; dims::Int = 1,
                        kwargs...)
    return cor2cov_zero!(Statistics.cor(ce, X; dims = dims, kwargs...),
                         Statistics.std(library_covariance_estimator(ce.ve), X; dims = dims,
                                        kwargs...))
end
"""
    gap_fill_value(ce::StatsBase.CovarianceEstimator) -> Number

Return the value that replaces a gapped cell of a sample before the sample goes to `ce`.

A gapped sample has a non-finite cell because the asset was absent at that observation, and not because a computation failed. A consumer that holds such a sample and a covariance estimator cannot know which value the estimator needs. The consumer calls this function, and the value depends on the estimator alone.

When the value is finite, the consumer writes it over every gapped cell before it gives the sample to the estimator. The estimator then gets a complete sample and no mask. When the value is not finite, the consumer keeps the gaps. It gives the active mask that explains them to `Statistics.cov(ce, X; dims, amsk)`, and an estimator that returns a non-finite value must implement that method.

The fallback value is zero. A plain moment estimator refuses a gapped sample, and zero is the neutral value of a standardised series. An estimator that accepts gaps returns `NaN`. That one method is all that such an estimator adds to this function.

A covariance estimator can hold another covariance estimator, so the value is recursive:

  - An estimator that gives the sample and its keywords to its inner estimator with no change returns the value of its inner estimator. [`PortfolioOptimisersCovariance`](@ref), [`CorrelationCovariance`](@ref), [`GeodesicShrinkageCovariance`](@ref), [`ThresholdedCovariance`](@ref), [`GraphicalLassoCovariance`](@ref) and [`BlockDiagonalCovariance`](@ref) are such estimators. A [`WindowedCovariance`](@ref) selects the observations of its window and reads no cell of them, so it is one too. So a wrapper around an estimator that accepts gaps keeps the gaps.
  - An estimator that reads the sample before it calls its inner estimator keeps the fallback. [`Covariance`](@ref) is one of them, because its expected returns estimator reads the sample. It refuses the gap itself, whatever its inner estimator returns.
  - A [`Covariance`](@ref) with a [`CoveragePolicy`](@ref) reads the gaps itself, over the observations of each pair, so it returns `NaN`. A wrapper around it keeps the gaps.

# Arguments

  - $(arg_dict[:ce])

# Returns

  - `fv::Number`: The value of a gapped cell. It is zero for a plain estimator and `NaN` for an estimator that accepts gaps.

# Related

  - [`ExpWeightedCovariance`](@ref)
  - [`RegimeAdjustedExpWeightedCovariance`](@ref)
  - [`cross_sectional_idiosyncratic_covariance`](@ref)
"""
function gap_fill_value(::StatsBase.CovarianceEstimator)
    return 0
end
"""
    moment_window_and_weights(
        X::VecNum_MatNum,
        w::Option{<:ObsWeights},
        args...;
        dims::Int = 1,
        kwargs...
    ) -> (VecNum_MatNum, Option{<:StatsBase.AbstractWeights})
    moment_window_and_weights(
        X::VecNum_MatNum,
        w::Option{<:ObsWeights},
        window::VecInt;
        dims::Int = 1,
        kwargs...
    ) -> (VecNum_MatNum, Option{<:StatsBase.AbstractWeights})

Apply the observation window to the data, and resolve the observation weights over the windowed data.

The function takes the view of `X` over the observations that `window` indexes, and resolves the observation weights over that view. The caller resolves `window` with [`get_window`](@ref) before the call, so an `Int` window is already a range here.

# Algorithm

 1. Without a `window`, `X` passes through unchanged, and step 3 resolves the weights over the whole of it.
 2. With a `window`, take the view of `X` over those observations. For a matrix that is `view(X, window, :)` when `dims == 1`, and `view(X, :, window)` when `dims == 2`. For a vector it is `view(X, window)`. Index `w` to the same observations with [`nothing_scalar_array_getindex`](@ref).
 3. Resolve the observation weights with [`get_observation_weights`](@ref), over `w` and the `X` of the step above.
 4. Return that `X` and the resolved `w`.

# Arguments

  - $(arg_dict[:X_Xv])
  - $(arg_dict[:oow])
  - Either:
      + $(arg_dict[:ignargs])
      + $(arg_dict[:window])
  - $(arg_dict[:dims]) The function ignores it when `X` is a vector.
  - $(arg_dict[:ignkwargs])

# Returns

  - `X::VecNum_MatNum`: The data over the window, or all of the data when there is no window.
  - `w::Option{<:StatsBase.AbstractWeights}`: The resolved observation weights over the same observations.

# Related

  - [`get_window`](@ref)
  - [`get_observation_weights`](@ref)
  - [`nothing_scalar_array_getindex`](@ref)
"""
function moment_window_and_weights(X::MatNum, w::Option{<:ObsWeights}, args...;
                                   dims::Int = 1, kwargs...)
    w = get_observation_weights(w, X; dims = dims, kwargs...)
    return X, w
end
function moment_window_and_weights(X::VecNum, w::Option{<:ObsWeights}, args...; kwargs...)
    w = get_observation_weights(w, X; kwargs...)
    return X, w
end
function moment_window_and_weights(X::MatNum, w::Option{<:ObsWeights}, window::VecInt;
                                   dims::Int = 1, kwargs...)
    X = isone(dims) ? view(X, window, :) : view(X, :, window)
    w = nothing_scalar_array_getindex(w, window)
    w = get_observation_weights(w, X; dims = dims, kwargs...)
    return X, w
end
function moment_window_and_weights(X::VecNum, w::Option{<:ObsWeights}, window::VecInt;
                                   kwargs...)
    X = view(X, window)
    w = nothing_scalar_array_getindex(w, window)
    w = get_observation_weights(w, X; kwargs...)
    return X, w
end
"""
    asset_axis_moment(val::Option{<:Num_ArrNum}, dims::Int) -> Option{<:Num_ArrNum}

Shape a moment that is a vector along the axis of the assets, so that a broadcast pairs it with the returns by asset.

Each mean, variance and standard deviation of an estimator of the library is a matrix with one row or one column. `Statistics.mean(X; dims = dims)` and `Statistics.var(X; dims = dims)` give the same shape. The estimators that compute a vector shape it with this function. An estimator of a user and the `mean` keyword of a caller can still give a vector.

A broadcast reads a vector as a column. Under `dims = 1`, it then pairs the value of one asset with one observation of every asset. The sizes agree when the sample has as many observations as assets, so the result is wrong with no error.

# Arguments

  - `val`: The mean, the variance or the standard deviation, an array or a number. It is `nothing` when a caller gives no mean.
  - $(arg_dict[:dims])

# Returns

  - `val::Option{<:Num_ArrNum}`: A `(1, N)` matrix if `val` is a vector and `dims == 1`, and an `(N, 1)` matrix if `val` is a vector and `dims == 2`. The matrix shares its memory with the vector. Every other `val` is the input without change.

# Related

  - [`weighted_centre`](@ref)
  - [`GeneralCovariance`](@ref)
  - [`ShrunkExpectedReturns`](@ref)
  - [`AbstractExpectedReturnsEstimator`](@ref)
  - [`AbstractVarianceEstimator`](@ref)
"""
function asset_axis_moment(val::Option{<:Num_ArrNum}, dims::Int)
    return isa(val, AbstractVector) ? insertdims(val; dims = dims) : val
end
"""
    weighted_centre(X::MatNum, me::AbstractExpectedReturnsEstimator,
                    w::Option{<:ObsWeights}; dims::Int = 1, mean = nothing,
                    kwargs...) -> Union{Number, ArrNum}

Resolve the centre of a moment estimator with the same observation weights as its deviations.

The observation weights of a moment estimator apply to its centre, and not only to its deviations. This function holds that rule, so [`SimpleVariance`](@ref), [`Covariance`](@ref), [`Coskewness`](@ref) and [`Cokurtosis`](@ref) compute their centre in the same way.

# Algorithm

 1. When `mean` is not `nothing`, take it as the centre. Use the keyword for a centre that `w` does not describe.
 2. When `w` is `nothing`, take `Statistics.mean(me, X; dims = dims, kwargs...)`.
 3. Otherwise, rebuild `me` with `w` through [`factory`](@ref), so that the centre has the weights of the deviations. Take the mean of the rebuilt estimator.
 4. Shape a centre that is a vector along the axis of the assets with [`asset_axis_moment`](@ref), and return it. Every other centre keeps its shape.

Step 2 makes the function faster and does not change the value. `w` comes from a field, so its type selects the branch. Without step 2, a windowed loop rebuilds the estimator tree of `me` once for each window.

# Arguments

  - $(arg_dict[:X])
  - $(arg_dict[:me])
  - $(arg_dict[:oow])
  - $(arg_dict[:dims])
  - $(arg_dict[:omean])
  - `kwargs...`: More keyword arguments for the expected returns estimator.

# Returns

  - `mu::Union{Number, ArrNum}`: The centre, weighted by `w` when `w` is not `nothing`. A broadcast subtracts it from `X`.

# Related

  - [`AbstractExpectedReturnsEstimator`](@ref)
  - [`asset_axis_moment`](@ref)
  - [`demean_returns`](@ref)
  - [`covariance_centre_and_estimator`](@ref)
  - [`factory`](@ref)
"""
function weighted_centre(X::MatNum, me::AbstractExpectedReturnsEstimator,
                         w::Option{<:ObsWeights}; dims::Int = 1, mean = nothing, kwargs...)
    mu = if !isnothing(mean)
        mean
    elseif isnothing(w)
        Statistics.mean(me, X; dims = dims, kwargs...)
    else
        Statistics.mean(factory(me, w), X; dims = dims, kwargs...)
    end
    return asset_axis_moment(mu, dims)
end
"""
    covariance_centre(ce::StatsBase.SimpleCovariance, X::MatNum,
                      w::Option{<:StatsBase.AbstractWeights}, mean::Nothing;
                      dims::Int = 1) -> MatNum
    covariance_centre(ce::StatsBase.CovarianceEstimator, X::MatNum,
                      w::Option{<:StatsBase.AbstractWeights}, mean; dims::Int = 1)

Return the centre that [`robust_cov`](@ref) gives to the estimator `ce`.

A `StatsBase.SimpleCovariance` with no centre subtracts the mean of `Statistics`, which can miss a constant by one unit in the last place. The variance of a constant column is then about `1e-38` and not zero. The first method therefore gives it the mean of [`sample_mean`](@ref). The covariance between the other columns keeps its bits. The second method returns `mean` without change. A centre of the caller stays, and an estimator of another package can read a missing centre as a rule of its own.

# Arguments

  - `ce`: The estimator of `StatsBase` that computes the covariance matrix.
  - $(arg_dict[:X])
  - $(arg_dict[:oow])
  - $(arg_dict[:omean])
  - $(arg_dict[:dims])

# Returns

  - `mu`: The centre, or `nothing` when `ce` computes its own.

# Related

  - [`robust_cov`](@ref)
  - [`sample_mean`](@ref)
  - [`weighted_centre`](@ref)
"""
function covariance_centre(::StatsBase.SimpleCovariance, X::MatNum,
                           w::Option{<:StatsBase.AbstractWeights}, ::Nothing; dims::Int = 1)
    return sample_mean(X, w; dims = dims)
end
function covariance_centre(::StatsBase.CovarianceEstimator, ::MatNum,
                           ::Option{<:StatsBase.AbstractWeights}, mean; dims::Int = 1)
    return mean
end
"""
    demean_returns(X::MatNum, me::AbstractExpectedReturnsEstimator; dims::Int = 1, mean = nothing,
                   kwargs...) -> MatNum

Subtracts the mean of each asset from the returns in `X`.

The expected returns estimator `me` computes the mean, unless the caller gives `mean`.

# Algorithm

 1. Resolve the centre `mu` with [`weighted_centre`](@ref). When `mean` is `nothing`, the estimator computes `mu`. Otherwise `mu` is `mean`. The estimator uses its own weights, and this function adds no weights.
 2. Subtract `mu` from `X` by broadcast, and return the result. `dims` is the axis of the observations, and [`weighted_centre`](@ref) gives `mu` along the other axis. The broadcast then subtracts one value for each asset from every observation of that asset.

# Arguments

  - $(arg_dict[:X])
  - $(arg_dict[:me])
  - $(arg_dict[:dims])
  - $(arg_dict[:omean])
  - `kwargs...`: More keyword arguments for the expected returns estimator.

# Returns

  - `X::MatNum`: The demeaned returns matrix.

# Related

  - [`AbstractExpectedReturnsEstimator`](@ref)
  - [`weighted_centre`](@ref)
"""
function demean_returns(X::MatNum, me::AbstractExpectedReturnsEstimator; dims::Int = 1,
                        mean = nothing, kwargs...)
    return X .- weighted_centre(X, me, nothing; dims = dims, mean = mean, kwargs...)
end
"""
    cov2cor_nan!(sigma::MatNum, s::VecNum = sqrt.(LinearAlgebra.diag(sigma))) -> MatNum

Rescale a covariance matrix to its correlation matrix in place, with a `NaN` diagonal entry for each asset whose correlation is not defined.

The correlation of asset ``i`` with itself is ``\\sigma_{ii} / (s_i s_i)``. A zero standard deviation, the one of a constant return, makes it ``0 / 0``. A standard deviation that is not finite, the one of an asset outside the Coverage Universe, makes it `NaN` too. `StatsBase.cov2cor!` writes one on the whole diagonal, so it gives such an asset a correlation of one with itself and `NaN` with every other asset. This function writes the `NaN` back on the diagonal. The row of the asset is then `NaN` at every entry, as the row of an asset that a distance reader refuses is, see [`DistanceReaderRefusalError`](@ref). A matrix holds no data, so the function cannot find a constant whose variance rounding left above zero. The `cor` of an estimator that reads the data marks such an asset, see [`constant_column_correlation!`](@ref).

# Algorithm

 1. Rescale `sigma` with `StatsBase.cov2cor!` and `s`.
 2. Write `NaN` on the diagonal wherever `s[i]` is zero or not finite, with [`undefined_correlation_diagonal!`](@ref).

# Arguments

  - $(arg_dict[:sigrho])
  - `s`: The standard deviations, the square roots of the diagonal of `sigma` by default.

# Returns

  - `rho::MatNum`: The input matrix, rescaled in place to a correlation matrix.

# Related

  - [`undefined_correlation_diagonal!`](@ref)
  - [`DistanceReaderRefusalError`](@ref)
  - [`assert_distance_reader_rows`](@ref)
  - [`GeodesicShrinkageCovariance`](@ref)
"""
function cov2cor_nan!(sigma::MatNum, s::VecNum = sqrt.(LinearAlgebra.diag(sigma)))
    return undefined_correlation_diagonal!(StatsBase.cov2cor!(sigma, s), s)
end
"""
    cor2cov_zero!(rho::MatNum, s::ArrNum) -> MatNum

Scale the correlation matrix `rho` into a covariance matrix in place, and give each asset with a scale of zero a zero row and column.

The correlation of a constant asset is `0 / 0`, so the library writes `NaN` on its row, see [`cov2cor_nan!`](@ref). The covariance of that asset with every other one is zero. The product of `StatsBase.cor2cov!` is `0 * NaN` there, which is `NaN`.

# Algorithm

 1. Scale `rho` with `StatsBase.cor2cov!`.
 2. When an entry of `s` is zero, set the rows and columns of the zero variances to zero with [`zero_variance_rows!`](@ref). The step reads the assets with a finite scale alone, so the `NaN` row of an asset that the fit did not estimate stays.
 3. Return `rho`. A `NaN` between two assets with a positive scale stays.

# Arguments

  - `rho`: The correlation matrix, `assets × assets`. It must be mutable.
  - `s`: The standard deviations of the assets.

# Returns

  - `sigma::MatNum`: The input matrix, which holds the covariances.

# Related

  - [`cov2cor_nan!`](@ref)
  - [`zero_variance_rows!`](@ref)
  - [`cov(ce::AbstractCovarianceEstimator, X::MatNum; dims::Int = 1, kwargs...)`](@ref)
  - [`cov(ce::ImpliedVolatility, X::MatNum; dims::Int = 1, mean = nothing, iv::Option{<:MatNum} = nothing, ivpa::Option{<:Num_VecNum} = nothing, kwargs...)`](@ref)
"""
function cor2cov_zero!(rho::MatNum, s::ArrNum)
    StatsBase.cor2cov!(rho, s)
    if any(iszero, s)
        zero_variance_rows!(rho, isfinite.(vec(s)))
    end
    return rho
end
"""
    undefined_correlation_diagonal!(rho::AbstractMatrix, s::VecNum) -> AbstractMatrix

Write `NaN` on the diagonal entry of each asset whose correlation with itself is not defined, in a correlation matrix whose diagonal a rescale set to one.

The correlation of asset ``i`` with itself is ``\\sigma_{ii} / (s_i s_i)``. It is ``0 / 0`` when the scale `s[i]` is zero, and `NaN` when `s[i]` is not finite. A standard deviation and a variance are zero together and finite together, so `s` can hold either of them. The rescale of `StatsBase` writes one on such an entry, and the entries of the row off the diagonal are already `NaN`.

# Algorithm

 1. For each `i` whose `s[i]` is zero or not finite, write `s[i] / s[i]` on `rho[i, i]`. The quotient is `NaN` in the number type of `s`.
 2. Return `rho`.

# Arguments

  - `rho`: The correlation matrix, `assets × assets`. It must be mutable.
  - `s`: The standard deviations or the variances of the assets.

# Returns

  - `rho::AbstractMatrix`: The input matrix, with a `NaN` diagonal entry for each undefined correlation.

# Related

  - [`cov2cor_nan!`](@ref)
  - [`constant_column_correlation!`](@ref)
"""
function undefined_correlation_diagonal!(rho::AbstractMatrix, s::VecNum)
    idx = findall(x -> iszero(x) || !isfinite(x), s)
    for i in idx
        rho[i, i] = s[i] / s[i]
    end
    return rho
end
"""
    constant_column_correlation!(rho::MatNum, X::MatNum, w::Option{<:VecNum} = nothing) -> MatNum

Write `NaN` on the row and the column of each constant column of `X`, after an estimator computed the correlation matrix `rho` of `X`.

The correlation of a constant return is `0 / 0` with every asset, itself included. The library gives such an asset a `NaN` row and column, its diagonal entry included, so a distance reader refuses it, see [`DistanceReaderRefusalError`](@ref). An estimator does not always give that row:

  - `StatsBase.corkendall` and `StatsBase.corspearman` give `NaN` at every other column and one on the diagonal.
  - The Pearson correlation of `StatsBase` subtracts a mean that can differ from the constant by one unit in the last place. The variance of the column is then about `1e-38`, not zero, and its correlations are rounding noise, not `NaN`. Cash at a constant return of `0.0005` gives such a column.

So the test reads the data, not `rho` or a variance. With observation weights, it reads the observations of positive weight alone, because the weighted moments do not read the others.

# Algorithm

 1. Take the rows of `X` whose weight in `w` is positive, or every row when `w` is `nothing`.
 2. For each column `i` of `X` whose entries on those rows are all equal, write `zero(T) / zero(T)` on row `i` and column `i` of `rho`, where `T` is the element type of `rho`.
 3. Return `rho`.

# Arguments

  - `rho`: The correlation matrix, `assets × assets`. It must be mutable.
  - `X`: The data matrix, `observations × assets`.
  - `w`: The observation weights, or `nothing`.

# Returns

  - `rho::MatNum`: The input matrix, with a `NaN` row and column for each constant column.

# Related

  - [`cov2cor_nan!`](@ref)
  - [`KendallCovariance`](@ref)
  - [`SpearmanCovariance`](@ref)
  - [`cor(ce::GeneralCovariance, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)`](@ref)
"""
function constant_column_correlation!(rho::MatNum, X::MatNum, w::Option{<:VecNum} = nothing)
    T = eltype(rho)
    rows = isnothing(w) ? axes(X, 1) : findall(>(zero(eltype(w))), w)
    for i in axes(X, 2)
        if allequal(view(X, rows, i))
            rho[i, :] .= zero(T) / zero(T)
            rho[:, i] .= zero(T) / zero(T)
        end
    end
    return rho
end
"""
    mark_constant_correlation!(est::StatsBase.SimpleCovariance, ce::AbstractCovarianceEstimator,
                               rho::AbstractMatrix, X::MatNum,
                               w::Option{<:StatsBase.AbstractWeights}; dims::Int = 1,
                               kwargs...) -> AbstractMatrix
    mark_constant_correlation!(est::StatsBase.CovarianceEstimator, ce::AbstractCovarianceEstimator,
                               rho::AbstractMatrix, X::MatNum,
                               w::Option{<:StatsBase.AbstractWeights}; dims::Int = 1,
                               mean = nothing, kwargs...) -> AbstractMatrix

Give each constant return the `NaN` row and column of an undefined correlation, in the correlation matrix `rho` that the inner estimator `est` of `ce` computed from `X`.

The Pearson correlation of a constant return is `0 / 0` with every asset, itself included, so the library gives the asset a `NaN` row and column, see [`cov2cor_nan!`](@ref). The method depends on `est`:

  - **`StatsBase.SimpleCovariance`**, the Pearson correlation. The mean of a constant can differ from the constant by one unit in the last place. The variance is then about `1e-38`, not zero, and the row holds rounding noise, not `NaN`. So the method tests the data with [`constant_column_correlation!`](@ref), on the observations of positive weight.
  - **Any other estimator.** An estimator such as a shrinkage defines the dependence of a constant, and keeps its values. The method looks for a `NaN` at a pair of assets whose diagonal entries are both not `NaN`. Where there is one, it reads the variances `v` from the diagonal of the covariance of the same fit. It writes `NaN` on the diagonal entry of each zero variance with [`undefined_correlation_diagonal!`](@ref), because `StatsBase` computes a correlation as `cov2cor!(cov(...))`, which writes one on its diagonal. A matrix with no such pair needs no second fit: an estimator of the library writes `NaN` on the diagonal of an undefined correlation itself. Its covariance can read parts that its correlation does not, such as the `ve` of a [`KendallCovariance`](@ref).

# Arguments

  - `est`: The inner estimator `ce.ce`. The method dispatches on it.
  - $(arg_dict[:ce])
  - `rho`: The correlation matrix, `assets × assets`. It must be mutable where the method writes.
  - $(arg_dict[:X])
  - `w`: The observation weights, or `nothing`.
  - $(arg_dict[:dims])
  - $(arg_dict[:omean])
  - `kwargs...`: More keyword arguments for the covariance of the second method.

# Returns

  - `rho::AbstractMatrix`: The input matrix, with the `NaN` entries of each constant return.

# Related

  - [`cor(ce::AbstractCovarianceEstimator, X::MatNum; dims::Int = 1, mean = nothing, kwargs...)`](@ref)
  - [`constant_column_correlation!`](@ref)
  - [`undefined_correlation_diagonal!`](@ref)
"""
function mark_constant_correlation!(::StatsBase.SimpleCovariance,
                                    ::AbstractCovarianceEstimator, rho::AbstractMatrix,
                                    X::MatNum, w::Option{<:StatsBase.AbstractWeights};
                                    dims::Int = 1, kwargs...)
    return constant_column_correlation!(rho, dims_oriented(dims, X), w)
end
function mark_constant_correlation!(::StatsBase.CovarianceEstimator,
                                    ce::AbstractCovarianceEstimator, rho::AbstractMatrix,
                                    X::MatNum, ::Option{<:StatsBase.AbstractWeights};
                                    dims::Int = 1, mean = nothing, kwargs...)
    # A zero variance makes its row `NaN`, so a matrix with no `NaN` has none to mark. A `NaN`
    # at a pair with a marked asset is that of the mark.
    marked(i) = isnan(rho[i, i])
    if any(isnan, rho) &&
       any(c -> isnan(rho[c]) && !marked(c[1]) && !marked(c[2]), CartesianIndices(rho))
        v = LinearAlgebra.diag(Statistics.cov(ce, X; dims = dims, mean = mean, kwargs...))
        undefined_correlation_diagonal!(rho, v)
    end
    return rho
end
# ---------------------------------------------------------------------------
# @windowed_estimator — one declaration per windowed moment estimator (ADR 0039)
# ---------------------------------------------------------------------------
"""
    WINDOWED_ESTIMATOR_KEYS

The assignment keys that a [`@windowed_estimator`](@ref) body accepts, in addition to the one
`field::Type = default` line. The macro refuses every other key at macro-expansion time, with a
[`did_you_mean`](@ref) suggestion. So a mistyped key raises an error, and cannot make a wrong
docstring or omit a forwarding method.

# Related

  - [`@windowed_estimator`](@ref)
"""
const WINDOWED_ESTIMATOR_KEYS = (:noun, :forward, :doctest)
"""
    WINDOWED_ESTIMATOR_INPUTS

The input types that a `forward` entry of [`@windowed_estimator`](@ref) can declare.
`MatNum` makes the matrix forwarding method and the Asset Panel forwarding method of the same
generic. The matrix method passes `dims` and `iv` to [`windowed_preamble`](@ref). `VecNum`
makes the vector forwarding method.

# Related

  - [`@windowed_estimator`](@ref)
"""
const WINDOWED_ESTIMATOR_INPUTS = (:MatNum, :VecNum)
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Throw an [`ArgumentError`](https://docs.julialang.org/en/v1/base/base/#Core.ArgumentError) at macro-expansion time for a wrong [`@windowed_estimator`](@ref) declaration.

# Arguments

  - `msg::AbstractString`: The body of the message. The function puts `@windowed_estimator: ` before it, so every message of the macro starts with the same prefix.

# Validation

  - The function always raises, so it never returns to its caller.

# Related

  - [`@windowed_estimator`](@ref)
"""
function windowed_estimator_error(msg::AbstractString)
    return throw(ArgumentError("@windowed_estimator: " * msg))
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Check that `key` names an entry of `dict`. When it does not, raise an error that ends with a
[`did_you_mean`](@ref) suggestion. The message names the table `what`.

# Arguments

  - `key::Symbol`: The key the declaration wrote.
  - `dict::AbstractDict`: The table the key must name an entry of.
  - `what::AbstractString`: The name of that table. The message contains it.

# Validation

  - `haskey(dict, key)`. For a key that names no entry, the function raises through [`windowed_estimator_error`](@ref), and the message ends with the suffix from [`suggest_declared_key`](@ref).

# Returns

  - `key::Symbol`: The key, unchanged, so a caller can check the key and bind it in one expression.

# Related

  - [`@windowed_estimator`](@ref)
  - [`did_you_mean`](@ref)
"""
function windowed_estimator_check_key(key::Symbol, dict::AbstractDict, what::AbstractString)
    if !haskey(dict, key)
        windowed_estimator_error("`$(key)` is not a `$(what)` key" *
                                 suggest_declared_key(key, keys(dict)) *
                                 ".")
    end
    return key
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Parse the `field::Type = default` line of a [`@windowed_estimator`](@ref) body into the
field name of the inner estimator, its declared type, and its default in the keyword constructor.

The field name is also the [`field_dict`](@ref) key of the generated field docstring, and the
argument name of every generated forwarding method. So it must follow the naming convention of
the library, which uses `me`, `ce`, `ve`, `ske` and `kte`.

# Algorithm

 1. Read the field name and its declared type from the left of the `=`, giving `name` and `type`.
 2. Check `name` against [`field_dict`](@ref) with [`windowed_estimator_check_key`](@ref).
 3. Return `name`, `type`, and the right of the `=`, which is the keyword-constructor default.

# Arguments

  - `ex`: The one `field::Type = default` line of the declaration body.

# Validation

  - `ex` reads `field::Type = default`. Any other shape raises.
  - The field name is a `Symbol`. Any other name raises.
  - The field name names an entry of [`field_dict`](@ref).

# Returns

  - `(name, type, default)`: The field name, its declared type, and its keyword-constructor default.

# Related

  - [`@windowed_estimator`](@ref)
"""
function windowed_parse_field(ex)
    if !(Meta.isexpr(ex, :(=)) &&
         Meta.isexpr(ex.args[1], :(::)) &&
         length(ex.args[1].args) == 2)
        windowed_estimator_error("the inner estimator must be declared as `field::Type = default`; got `$(ex)`.")
    end
    name, type = ex.args[1].args
    if !isa(name, Symbol)
        windowed_estimator_error("the inner estimator's field name must be a symbol; got `$(name)`.")
    end
    windowed_estimator_check_key(name, field_dict, "field_dict")
    return name, type, ex.args[2]
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Parse one `forward` entry of a [`@windowed_estimator`](@ref) body, such as
`generic(::MatNum; mean) => :ret_key`. The parts are the forwarded generic, its input type, a
flag for a `mean` keyword, and the [`ret_dict`](@ref) keys of its return values.

A `mean` in the mini-signature keeps `mean` out of the forwarded `kwargs...`. Without it,
`mean` goes into `kwargs...` and from there to [`windowed_preamble`](@ref).

# Algorithm

 1. Split `ex` at the `=>`, giving the mini-signature `sig` and the return keys `rets`.
 2. Read the forwarded generic from the head of `sig`, giving `gen`.
 3. Read each argument of `sig`. A `mean` keyword sets `has_mean`. The one positional argument type sets `input`.
 4. Check `input` against [`WINDOWED_ESTIMATOR_INPUTS`](@ref).
 5. Check every entry of `rets` against [`ret_dict`](@ref) with [`windowed_estimator_check_key`](@ref), and collect the entries into `keys_`.
 6. Return `gen`, `input`, `has_mean` and `keys_`.

# Arguments

  - `ex`: One entry of the `forward` vector of the declaration body.

# Validation

  - `ex` reads `generic(::Input[; mean]) => :ret_key`, or `=> (:k1, :k2)` for a tuple return. Any other shape raises.
  - The left of the `=>` is a call.
  - `mean` is the only keyword that the mini-signature can name.
  - The mini-signature declares exactly one positional argument type.
  - That type names an entry of [`WINDOWED_ESTIMATOR_INPUTS`](@ref).
  - Every return key is a quoted symbol, and names an entry of [`ret_dict`](@ref).

# Returns

  - `(gen, input, has_mean, keys_)`: The forwarded generic, its input type, whether the mini-signature names `mean`, and the [`ret_dict`](@ref) keys of its return values.

# Related

  - [`@windowed_estimator`](@ref)
"""
function windowed_parse_forward(ex)
    if !(Meta.isexpr(ex, :call) && length(ex.args) == 3 && ex.args[1] === :(=>))
        windowed_estimator_error("each `forward` entry must read `generic(::MatNum[; mean]) => :ret_key` (or `=> (:k1, :k2)` for a tuple return); got `$(ex)`.")
    end
    sig, rets = ex.args[2], ex.args[3]
    if !Meta.isexpr(sig, :call)
        windowed_estimator_error("the left of a `forward` entry must be a call; got `$(sig)`.")
    end
    gen = sig.args[1]
    input, has_mean = nothing, false
    for arg in sig.args[2:end]
        if Meta.isexpr(arg, :parameters)
            for kw in arg.args
                if kw !== :mean
                    windowed_estimator_error("`mean` is the only keyword a `forward` entry may name; got `$(kw)`.")
                end
                has_mean = true
            end
        elseif Meta.isexpr(arg, :(::)) && length(arg.args) == 1
            if !isnothing(input)
                windowed_estimator_error("a `forward` entry takes exactly one positional argument type; got `$(sig)`.")
            end
            input = arg.args[1]
        else
            windowed_estimator_error("unexpected argument `$(arg)` in `forward` entry `$(sig)`.")
        end
    end
    if !(input in WINDOWED_ESTIMATOR_INPUTS)
        windowed_estimator_error("a `forward` entry's input type must be one of $(WINDOWED_ESTIMATOR_INPUTS); got `$(input)`.")
    end
    # `Any` is the last resort (#1979): the other branch is `rets.args`, a `Vector{Any}`.
    raw = Meta.isexpr(rets, :tuple) ? rets.args : Any[rets]
    keys_ = Symbol[]
    for r in raw
        if !(isa(r, QuoteNode) && isa(r.value, Symbol))
            windowed_estimator_error("`ret_dict` keys must be quoted symbols; got `$(r)`.")
        end
        push!(keys_, windowed_estimator_check_key(r.value, ret_dict, "ret_dict"))
    end
    return gen, input, has_mean, keys_
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Build the check that the inner constructor of a generated windowed estimator runs on its inner estimator.

A windowed estimator that forwards `cov` or `cor` calls them on its inner estimator, and a variance estimator has neither. So its inner constructor refuses a variance estimator with [`assert_covariance_estimator`](@ref). A windowed estimator that forwards only `mean`, `var`, `std` or a higher moment needs no such check. [`WindowedVariance`](@ref) holds a variance estimator on purpose.

# Algorithm

 1. Read the last name of the generic of each entry of `specs`. For `Statistics.cov`, it is `cov`. For a bare name, it is the name itself.
 2. When one of these names is `cov` or `cor`, return the call `assert_covariance_estimator(field, :field)`.
 3. Otherwise, return `nothing`, which adds no statement to the constructor.

# Arguments

  - `field::Symbol`: Name of the inner estimator's field.
  - `specs`: The parsed `forward` entries, as [`windowed_parse_forward`](@ref) returns them.

# Returns

  - `check::Option{Expr}`: The call to put in the inner constructor, or `nothing`.

# Related

  - [`@windowed_estimator`](@ref)
  - [`assert_covariance_estimator`](@ref)
"""
function windowed_relation_check(field::Symbol, specs)
    for (gen, _, _, _) in specs
        if (Meta.isexpr(gen, :.) ? gen.args[2].value : gen) in (:cov, :cor)
            return :(assert_covariance_estimator($field, $(QuoteNode(field))))
        end
    end
    return nothing
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Render the `generic(field::Name, X::Input)` reference to one generated forwarding method. The
`# Related` sections of the type and of the other generated methods use it.

The reference leaves out the keyword arguments. Documenter resolves an `@ref` by the positional
signature of the method, and the positional types are enough to find one method. The panel
method has a third positional argument, `pnl::Option{<:AssetPanel}`, after `X::MatNum`.

# Arguments

  - `gen`: The forwarded generic.
  - `field::Symbol`: Name of the inner estimator's field, which is also the argument name of the generated method.
  - `name::Symbol`: Name of the windowed estimator type.
  - `input::Symbol`: Input kind of the generated method, `:MatNum`, `:VecNum` or `:AssetPanel`.

# Returns

  - `ref::String`: A Documenter cross-reference to the generated method. It links the code span `gen(field::Name, X::Input)` to that method.

# Related

  - [`@windowed_estimator`](@ref)
"""
function windowed_method_ref(gen, field::Symbol, name::Symbol, input::Symbol)
    args = input === :AssetPanel ? "X::MatNum, pnl::Option{<:AssetPanel}" : "X::$(input)"
    return "[`$(gen)($(field)::$(name), $(args))`](@ref)"
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Render the signature line of the docstring of one generated forwarding method.

# Algorithm

 1. For the vector input, return `gen(field::Name, X::VecNum)`, with `; mean = nothing` when `has_mean` is set.
 2. Otherwise open `gen(field::Name, X::MatNum`, add `pnl::Option{<:AssetPanel}` for the panel input, and add the keywords: `dims`, then `mean` when `has_mean` is set, then `iv` for the matrix input alone, then `kwargs...`. The panel method takes `iv` in `kwargs...`.

# Arguments

  - `gen`: The forwarded generic.
  - `field::Symbol`: Name of the inner estimator's field, which is also the argument name of the generated method.
  - `name::Symbol`: Name of the windowed estimator type.
  - `input::Symbol`: Input kind of the generated method, `:MatNum`, `:VecNum` or `:AssetPanel`.
  - `has_mean::Bool`: `true` when the method declares a `mean` keyword.

# Returns

  - `sig::String`: The indented signature line.

# Related

  - [`windowed_method_doc`](@ref)
  - [`windowed_method_def`](@ref)
"""
function windowed_method_sig(gen, field::Symbol, name::Symbol, input::Symbol,
                             has_mean::Bool)
    if input === :VecNum
        return "    $(gen)($(field)::$(name), X::VecNum" *
               (has_mean ? "; mean = nothing" : "") *
               ")"
    end
    pnl = input === :AssetPanel
    return "    $(gen)($(field)::$(name), X::MatNum" *
           (pnl ? ", pnl::Option{<:AssetPanel}" : "") *
           "; dims::Int = 1, " *
           (has_mean ? "mean = nothing, " : "") *
           (pnl ? "" : "iv::Option{<:MatNum} = nothing, ") *
           "kwargs...)"
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Build the docstring for one generated forwarding method as an interpolation AST.

The function returns an `Expr(:string, ...)` and not a `String`, so each lookup of
[`arg_dict`](@ref) and [`ret_dict`](@ref) stays a live part of the `DocStr`, as a hand-written
`\$(arg_dict[:dims])` does.

# Algorithm

 1. Build the signature line `sig` with [`windowed_method_sig`](@ref). The matrix signature has `dims`, `iv` and `kwargs...`, and the vector signature has none of them. The panel signature has `pnl` after `X`, and takes `iv` in `kwargs...`. Each signature also has `mean` when `has_mean` is set.
 2. Start `parts` with `sig`, the summary sentences, the steps of the algorithm of the generated method, and the arguments heading with its two prose bullets. The panel method has one more step, the cut of the panel. The summary names the generic and not the noun of the type, because `std` on a `WindowedVariance` computes a standard deviation and not a variance.
 3. For the panel input, push the `arg_dict[:pnl_moment]` lookup as a live expression.
 4. For the matrix and panel inputs, push the `arg_dict[:dims]` lookup.
 5. When `has_mean` is set, push the `mean` bullet.
 6. For the matrix and panel inputs, push the `arg_dict[:oiv]` lookup and the `kwargs...` bullet.
 7. Push the returns heading, then one live `ret_dict` lookup per entry of `ret_keys`.
 8. Push the related heading, the type, every entry of `siblings`, and [`windowed_preamble`](@ref).
 9. Return `parts` wrapped in `Expr(:string, ...)`, so every lookup stays live.

# Arguments

  - `gen`: The forwarded generic.
  - `field::Symbol`: Name of the inner estimator's field, which is also the argument name of the generated method.
  - `name::Symbol`: Name of the windowed estimator type.
  - `input::Symbol`: Input kind of the generated method, `:MatNum`, `:VecNum` or `:AssetPanel`.
  - `has_mean::Bool`: `true` when the method declares a `mean` keyword.
  - `ret_keys::Vector{Symbol}`: The [`ret_dict`](@ref) keys documenting the return values.
  - `noun::AbstractString`: The capitalised noun phrase of the moment. The generated prose uses it.
  - `siblings::Vector{String}`: Cross-references to the other generated methods of the type, from [`windowed_method_ref`](@ref).

# Returns

  - `doc::Expr`: An `Expr(:string, ...)` holding the docstring, with every dictionary lookup left unevaluated.

# Related

  - [`@windowed_estimator`](@ref)
"""
function windowed_method_doc(gen, field::Symbol, name::Symbol, input::Symbol,
                             has_mean::Bool, ret_keys::Vector{Symbol}, noun::AbstractString,
                             siblings::Vector{String})
    lc = lowercasefirst(noun)
    is_mat = input !== :VecNum
    is_pnl = input === :AssetPanel
    n0 = Int(is_pnl)
    sig = windowed_method_sig(gen, field, name, input, has_mean)
    # The summary names the *generic*, not the type's noun: `std` on a WindowedVariance
    # computes a standard deviation, not a variance. `Any` is the last resort (#1979): `parts`
    # becomes the arguments of an `Expr(:string, …)`.
    parts = Any["\n", sig,
                "\n\nCompute `$(gen)` over a rolling or indexed window of observations, for $(is_pnl ? "an Asset Panel" : is_mat ? "a matrix" : "a vector") input.\n\nThe method selects a window of observations from `X`, and applies the observation weights when the estimator holds them. Then it calls the inner $(lc) estimator.$(is_pnl ? " It cuts the Asset Panel to the same observations and gives it to the inner estimator. A mask-aware inner estimator then reads the active mask of the window, and a plain one reduces to the Coverage Universe of the window." : "")\n\n# Algorithm\n\n$(is_pnl ? " 1. Cut `pnl` to the observations of the window with [`windowed_panel`](@ref).\n" : "") $(1 + n0). Resolve the window and the observation weights with [`windowed_preamble`](@ref). It returns `inner`, a copy of `$(field).$(field)` that holds the windowed weights, and the windowed `X`$(is_mat ? ", the windowed `iv`, and the `amsk` and `emsk` keywords cut to the window" : "").\n $(2 + n0). Call `$(gen)` on `inner` and the windowed `X`$(is_pnl ? " and `pnl`" : ""), and return its result. The inner estimator alone computes the value. This method changes only the observations and the weights that the inner estimator gets.\n\n# Arguments\n\n  - `$(field)`: Windowed $(lc) estimator.\n  - `X`: Data $(is_mat ? "matrix of asset returns, `observations × assets`" : "vector of returns").\n"]
    if is_pnl
        push!(parts, "  - ", :(arg_dict[:pnl_moment]), "\n")
    end
    if is_mat
        push!(parts, "  - ", :(arg_dict[:dims]), "\n")
    end
    if has_mean
        push!(parts,
              "  - `mean`: Optional precomputed mean, passed to the inner estimator.\n")
    end
    if is_pnl
        push!(parts,
              "  - `kwargs...`: More keyword arguments, passed to the inner estimator. The method cuts the `iv`, `amsk` and `emsk` keywords to the window.\n")
    elseif is_mat
        push!(parts, "  - ", :(arg_dict[:oiv]),
              "\n  - `kwargs...`: More keyword arguments, passed to the inner estimator. The method cuts the `amsk` and `emsk` keywords to the window.\n")
    end
    push!(parts, "\n# Returns\n")
    for k in ret_keys
        push!(parts, "\n  - ", :(ret_dict[$(QuoteNode(k))]))
    end
    push!(parts, "\n\n# Related\n\n  - [`$(name)`](@ref)\n")
    for s in siblings
        push!(parts, "  - ", s, "\n")
    end
    push!(parts, "  - [`windowed_preamble`](@ref)\n")
    return Expr(:string, parts...)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Build one generated forwarding method. The method resolves the window with
[`windowed_preamble`](@ref), and then calls the method of the inner estimator.

# Algorithm

 1. Build the three field accesses that the body reads. `field.field` is the inner estimator, `field.w` holds the observation weights, and `field.window` holds the window.
 2. For the vector input, build a method whose only keyword is `mean`, and only when `has_mean` is set. Its body binds `inner` and the windowed `X` with [`windowed_preamble`](@ref), and returns `gen` of the two. Return this method.
 3. Build the keyword list of the signature. It holds `dims`, then `mean` when `has_mean` is set, then `iv` and `kwargs...`. The panel method names no `iv`. As in the panel methods of the moment verbs, `iv` comes in `kwargs...`, and the preamble binds it from there.
 4. Build the matching keyword list of the inner call. It has the same names, and passes each value on. It passes the windowed `iv`, and the keywords `kw`, in which the two universe masks are cut to the window.
 5. For the panel input, the positional arguments are `field`, `X` and `pnl`, and the body opens with the cut of `pnl` to the window by [`windowed_panel`](@ref). For the matrix input, they are `field` and `X`.
 6. Build the body: one call to [`windowed_preamble`](@ref) that binds `inner`, the windowed `X`, `iv` and `kw`, then a `return` of `gen` applied to `inner`, that `X`, and the cut `pnl` for the panel input.
 7. Return the whole `Expr(:function, ...)`.

# Arguments

  - `gen`: The forwarded generic.
  - `field::Symbol`: Name of the inner estimator's field, which is also the argument name of the generated method.
  - `name::Symbol`: Name of the windowed estimator type.
  - `input::Symbol`: Input kind of the generated method, `:MatNum`, `:VecNum` or `:AssetPanel`.
  - `has_mean::Bool`: `true` when the method declares a `mean` keyword.

# Returns

  - `def::Expr`: The `Expr(:function, ...)` of the forwarding method.

# Related

  - [`@windowed_estimator`](@ref)
"""
function windowed_method_def(gen, field::Symbol, name::Symbol, input::Symbol,
                             has_mean::Bool)
    self = Expr(:(::), field, name)
    inner = Expr(:., field, QuoteNode(field))
    w = Expr(:., field, QuoteNode(:w))
    window = Expr(:., field, QuoteNode(:window))
    # `Any` is the last resort (#1979): each list below becomes the arguments of an `Expr`.
    if input === :VecNum
        kws = has_mean ? Any[Expr(:kw, :mean, nothing)] : Any[]
        call = has_mean ? Any[:(mean = mean)] : Any[]
        return Expr(:function,
                    Expr(:call, gen, Expr(:parameters, kws...), self, :(X::VecNum)),
                    quote
                        inner, X = windowed_preamble($inner, $w, $window, X)
                        return $(Expr(:call, gen, Expr(:parameters, call...), :inner, :X))
                    end)
    end
    kws = Any[Expr(:kw, :(dims::Int), 1)]
    call = Any[:(dims = dims)]
    if has_mean
        push!(kws, Expr(:kw, :mean, nothing))
        push!(call, :(mean = mean))
    end
    push!(call, :(iv = iv), :(kw...))
    # The panel method takes `iv` in `kwargs...`, as the panel methods of the moment verbs do,
    # and cuts the panel before `X` is rebound to the window.
    args, cargs, cut, pre = if input === :AssetPanel
        push!(kws, :(kwargs...))
        Any[self, :(X::MatNum), :(pnl::Option{<:AssetPanel})], Any[:inner, :X, :pnl],
        :(pnl = windowed_panel(pnl, get_window($window, X, dims), X, dims)),
        :(windowed_preamble($inner, $w, $window, X; dims = dims, kwargs...))
    else
        push!(kws, Expr(:kw, :(iv::Option{<:MatNum}), nothing), :(kwargs...))
        Any[self, :(X::MatNum)], Any[:inner, :X], nothing,
        :(windowed_preamble($inner, $w, $window, X; iv = iv, dims = dims, kwargs...))
    end
    return Expr(:function, Expr(:call, gen, Expr(:parameters, kws...), args...),
                quote
                    $cut
                    inner, X, iv, kw = $pre
                    return $(Expr(:call, gen, Expr(:parameters, call...), cargs...))
                end)
end
"""
$(DocStringExtensions.TYPEDSIGNATURES)

Build the type docstring of a generated windowed estimator as an interpolation AST.

The `DocStringExtensions` abbreviations and the dictionary lookups stay live, as in
[`windowed_method_doc`](@ref).

# Algorithm

 1. Read the name of the inner estimator from `default` into `inner_ref`. For a call such as `SimpleVariance()`, the name is the head of the call. For a bare name, it is the name itself.
 2. Start `parts` with the live `DocStringExtensions.TYPEDEF` abbreviation, the two summary sentences, the `# Fields` heading, and the live `DocStringExtensions.FIELDS` abbreviation.
 3. Push the `# Constructors` section and the keyword signature built from `name`, `field`, `ftype` and `default`. Then push the `## Validation` subsection, with the live `val_dict[:oow]` lookup and the window rule. When `refuses_variance` is `true`, the live `val_dict[:ce_cov]` lookup comes first.
 4. Push the three propagation subsections, `## Propagated parameters`, `## View parameters` and `## Observation weight parameters`. Each one names `field`, `w` and `cache` as the tags of the generated struct declare them.
 5. Push the `# Examples` section, fencing `doctest` as a `jldoctest` block.
 6. Push the `# Related` heading, the supertype, `inner_ref`, every entry of `methods`, the two window rules, and the four shared functions that the type implements: `factory`, `port_opt_view`, `obs_weights_view` and `windowed_preamble`.
 7. Return `parts` wrapped in `Expr(:string, ...)`, so every lookup stays live.

# Arguments

  - `name::Symbol`: Name of the windowed estimator type.
  - `super`: Its supertype.
  - `field::Symbol`: Name of the inner estimator's field.
  - `ftype`: Declared type of that field.
  - `default`: Its keyword-constructor default.
  - `noun::AbstractString`: The capitalised noun phrase of the moment. The generated prose uses it.
  - `doctest::AbstractString`: The body of the `jldoctest` block of the `# Examples` section, without its fences.
  - `methods::Vector{String}`: Cross-references to the generated methods of the type, from [`windowed_method_ref`](@ref).
  - `refuses_variance::Bool`: `true` when the type forwards `cov` or `cor`, so its inner constructor refuses a variance estimator through [`assert_covariance_estimator`](@ref).

# Returns

  - `doc::Expr`: An `Expr(:string, ...)` holding the docstring, with every abbreviation and lookup left unevaluated.

# Related

  - [`@windowed_estimator`](@ref)
"""
function windowed_type_doc(name::Symbol, super, field::Symbol, ftype, default,
                           noun::AbstractString, doctest::AbstractString,
                           methods::Vector{String}, refuses_variance::Bool)
    lc = lowercasefirst(noun)
    inner_ref = Meta.isexpr(default, :call) ? default.args[1] : default
    # `Any` is the last resort (#1979): `validation` and `parts` become the arguments of an
    # `Expr(:string, …)`.
    validation = if refuses_variance
        Any[:(val_dict[:ce_cov]), "\n  - ", :(val_dict[:oow])]
    else
        Any[:(val_dict[:oow])]
    end
    parts = Any["\n", :(DocStringExtensions.TYPEDEF),
                "\n\nFits an inner $(lc) estimator on a rolling or indexed window of observations.\n\n`$(name)` holds another $(lc) estimator, and applies it to the observations of a window, with optional observation weights. So the estimate can follow the most recent observations, or give them more weight.\n\n# Fields\n\n",
                :(DocStringExtensions.FIELDS),
                "\n\n# Constructors\n\n    $(name)(;\n        $(field)::$(ftype) = $(default),\n        w::Option{<:ObsWeights} = nothing,\n        window::Option{<:Int_VecInt} = nothing,\n        rule::AbstractWindowRule = RollingWindow(),\n        cache::Option{<:AbstractPartialFitState} = nothing\n    ) -> $(name)\n\nEach keyword sets the struct field of the same name.\n\n## Validation\n\n  - ",
                validation...,
                "\n  - If `window` is not `nothing`, it must be nonempty, nonnegative and finite.\n\n## Propagated parameters\n\n[`factory`](@ref) passes its arguments on to these `@fprop` fields:\n\n  - `$(field)`: Recursively updated through [`factory`](@ref).\n  - `w`: Replaced with the incoming [`ObsWeights`](@ref).\n  - `cache`: Carried unchanged through [`factory`](@ref).\n\n## View parameters\n\n[`port_opt_view`](@ref) takes the view of these `@vprop` fields at the selected indices:\n\n  - `$(field)`: Recursively viewed through [`port_opt_view`](@ref).\n  - `cache`: Sliced to the selected assets through [`port_opt_view`](@ref).\n\n## Observation weight parameters\n\n[`obs_weights_view`](@ref) indexes these fields to the selected observations:\n\n  - `$(field)`: Recursively indexed through [`obs_weights_view`](@ref).\n  - `w`: Indexed to the selected observations through [`obs_weights_view`](@ref).\n\n# Examples\n\n```jldoctest\n$(strip(doctest))\n```\n\n# Related\n\n  - [`$(super)`](@ref)\n  - [`$(inner_ref)`](@ref)\n"]
    for m in methods
        push!(parts, "  - ", m, "\n")
    end
    push!(parts,
          "  - [`RollingWindow`](@ref)\n  - [`SeedWindow`](@ref)\n  - [`factory`](@ref)\n  - [`port_opt_view`](@ref)\n  - [`obs_weights_view`](@ref)\n  - [`windowed_preamble`](@ref)\n")
    return Expr(:string, parts...)
end
"""
    @windowed_estimator Name <: Super begin
        field::FieldType = Default()
        noun    = "Noun"
        forward = [generic(::MatNum; mean) => :ret_key, ...]
        doctest = \"\"\"...\"\"\"
    end

Declare a windowed moment estimator, which applies an inner moment estimator to a window of
observations.

The windowed estimator binds the observation weights to the window. The inner estimator
computes the moment in the same way as without a window.

One call of the macro declares all the parts of the windowed estimator:

  - The [`@propagatable`](@ref) `@concrete` struct. Its fields are the inner estimator tagged
    `@fprop @vprop`, `w` tagged `@wprop`, `window`, `rule`, and a `cache` tagged
    `@fprop @vprop` that holds a partial-fit state.
  - The two constructors with their validation.
  - One forwarding method for each `forward` entry, and one Asset Panel method for each matrix
    entry.
  - The `export` of the type, and every docstring.

The library has five nominal types and not one parametric `Windowed{E}`. Each type implements a
different generic, and must subtype a different abstract estimator, such as
`AbstractCovarianceEstimator` or `AbstractCoskewnessEstimator`. Dispatch across the library reads these
supertypes, and a Julia struct cannot take its supertype from a type parameter. This macro keeps
the five types the same in every other part.

# Body

  - `field::FieldType = Default()`: The inner estimator. The field name is also its
    [`field_dict`](@ref) key and the argument name of every generated method. So it must
    follow the naming convention of the library, which uses `me`, `ce`, `ve`, `ske` and `kte`.
  - `noun`: The capitalised noun phrase of the moment, for example `"Expected returns"`. All
    the generated prose uses it.
  - `forward`: One mini-signature for each generic to forward, with the [`ret_dict`](@ref)
    keys of its return values. A `mean` in the mini-signature makes `mean` a named keyword of
    the generated method. Without it, `mean` goes into `kwargs...` and from there to
    [`windowed_preamble`](@ref).
  - `doctest`: The body of the `jldoctest` block of the `# Examples` section, without its
    fences.

At macro-expansion time, the macro refuses an unknown key, a wrong `forward` entry, and an
unknown key of `field_dict` or `ret_dict`. The error for an unknown key ends with a
[`did_you_mean`](@ref) suggestion.

# Algorithm

 1. Read `name` and `super` from the header.
 2. Read the body once. [`windowed_parse_field`](@ref) parses the one `field::Type = default` line, and returns `field`, `ftype` and `default`. The `noun`, `forward` and `doctest` lines bind their values. Any other key raises an error.
 3. Parse every entry of `forward` with [`windowed_parse_forward`](@ref), giving `specs`. Append one `:AssetPanel` copy of each `MatNum` entry, so every matrix generic also gets its Asset Panel method.
 4. Render one cross-reference per entry of `specs` with [`windowed_method_ref`](@ref), giving `refs`.
 5. For each entry of `specs`, build one documented forwarding method: [`windowed_method_doc`](@ref) writes its docstring, and [`windowed_method_def`](@ref) writes its body. Each method's `# Related` section lists the `refs` of its siblings and not its own.
 6. Build `structexpr`, the `@concrete` struct. It declares the inner estimator tagged `@fprop @vprop`, `w` tagged `@wprop`, `window` and `rule` with no tag, and `cache` tagged `@fprop @vprop`, each with its live [`field_dict`](@ref) lookup, and the inner constructor that validates `w` and `window`. When an entry of `specs` forwards `cov` or `cor`, the inner constructor also refuses a variance estimator as the inner estimator, with the check that [`windowed_relation_check`](@ref) builds.
 7. Build `kwctor`, the keyword constructor, whose defaults are `default`, `nothing`, `nothing`, [`RollingWindow`](@ref)`()` and `nothing`.
 8. Write the type's docstring with [`windowed_type_doc`](@ref), and attach it to `structexpr` wrapped in `@propagatable @concrete`.
 9. Return the escaped block: the documented struct, `kwctor`, the forwarding methods, and the `export` of `name`.

# Validation

  - The header reads `Name <: Super`, and `Name` is a `Symbol`.
  - The declaration body is a `begin ... end` block, and every line of it is an assignment.
  - At most one `field::Type = default` line appears.
  - Every other key names an entry of [`WINDOWED_ESTIMATOR_KEYS`](@ref). An unknown key raises with a [`suggest_declared_key`](@ref) suffix.
  - All four of `field::Type = default`, `noun`, `forward` and `doctest` are present.
  - `noun` and `doctest` are string literals.
  - `forward` is a vector, and it declares at least one generic.
  - Every failure above raises an `ArgumentError` through [`windowed_estimator_error`](@ref), at macro-expansion time.

# Returns

  - `ex::Expr`: The escaped block that declares the whole family member.

# Examples

```julia
@windowed_estimator WindowedVariance <: AbstractVarianceEstimator begin
    ve::AbstractVarianceEstimator = SimpleVariance()
    noun = "Variance"
    forward = [Statistics.var(::MatNum; mean) => :vararr,
               Statistics.var(::VecNum; mean) => :varnum]
    doctest = \"""
    julia> WindowedVariance()
    ...
    \"""
end
```

# Related

  - [`windowed_preamble`](@ref)
  - [`@propagatable`](@ref)
  - [`WindowedExpectedReturns`](@ref)
  - [`WindowedCovariance`](@ref)
  - [`WindowedVariance`](@ref)
  - [`WindowedCoskewness`](@ref)
  - [`WindowedCokurtosis`](@ref)
"""
macro windowed_estimator(head, body)
    if !(Meta.isexpr(head, :<:) && isa(head.args[1], Symbol))
        windowed_estimator_error("the header must read `Name <: Super`; got `$(head)`.")
    end
    name, super = head.args
    if !Meta.isexpr(body, :block)
        windowed_estimator_error("the declaration body must be a `begin ... end` block.")
    end
    field, ftype, default = nothing, nothing, nothing
    noun, forward, doctest = nothing, nothing, nothing
    for stmt in body.args
        if isa(stmt, LineNumberNode)
            continue
        end
        if !Meta.isexpr(stmt, :(=))
            windowed_estimator_error("every line of the body must be an assignment; got `$(stmt)`.")
        end
        lhs = stmt.args[1]
        if Meta.isexpr(lhs, :(::))
            if !isnothing(field)
                windowed_estimator_error("exactly one `field::Type = default` line is allowed.")
            end
            field, ftype, default = windowed_parse_field(stmt)
        elseif lhs === :noun
            noun = stmt.args[2]
        elseif lhs === :forward
            if !Meta.isexpr(stmt.args[2], :vect)
                windowed_estimator_error("`forward` must be a vector of `generic(::Input) => :ret_key` entries.")
            end
            forward = stmt.args[2].args
        elseif lhs === :doctest
            doctest = stmt.args[2]
        else
            windowed_estimator_error("`$(lhs)` is not a recognised key" *
                                     suggest_declared_key(lhs, WINDOWED_ESTIMATOR_KEYS) *
                                     ".")
        end
    end
    # A check of `field` by itself tells inference that `field` is a `Symbol` below.
    if isnothing(field)
        windowed_estimator_error("missing required `field::Type = default` declaration.")
    end
    for (val, key) in ((noun, "noun"), (forward, "forward"), (doctest, "doctest"))
        isnothing(val) && windowed_estimator_error("missing required `$(key)` declaration.")
    end
    if !isa(noun, AbstractString) || !isa(doctest, AbstractString)
        windowed_estimator_error("`noun` and `doctest` must be string literals.")
    end
    if isempty(forward)
        windowed_estimator_error("`forward` must declare at least one generic.")
    end
    specs = [windowed_parse_forward(f) for f in forward]
    append!(specs, [(g, :AssetPanel, m, k) for (g, i, m, k) in specs if i === :MatNum])
    # The parse above assigns `field` twice, and a closure boxes a name that is assigned twice.
    refs = let field = field
        [windowed_method_ref(gen, field, name, input) for (gen, input, _, _) in specs]
    end
    # `Any` is the last resort (#1979): `defs` becomes the arguments of an `Expr(:block, …)`.
    defs = Any[]
    siblings = String[]
    for (i, (gen, input, has_mean, ret_keys)) in pairs(specs)
        append!(empty!(siblings), (r for (j, r) in pairs(refs) if j != i))
        push!(defs,
              Expr(:macrocall, GlobalRef(Core, Symbol("@doc")), LineNumberNode(@__LINE__),
                   windowed_method_doc(gen, field, name, input, has_mean, ret_keys, noun,
                                       siblings),
                   windowed_method_def(gen, field, name, input, has_mean)))
    end
    # The inner estimator and `cache` are both tagged `@fprop @vprop`.
    tagged(f) = Expr(:macrocall, Symbol("@fprop"), LineNumberNode(@__LINE__),
                     Expr(:macrocall, Symbol("@vprop"), LineNumberNode(@__LINE__), f))
    relation_check = windowed_relation_check(field, specs)
    structexpr = Expr(:struct, false, Expr(:<:, name, super),
                      Expr(:block, Expr(:string, :(field_dict[$(QuoteNode(field))])),
                           tagged(field), Expr(:string, :(field_dict[:oow])),
                           Expr(:macrocall, Symbol("@wprop"), LineNumberNode(@__LINE__),
                                :w), Expr(:string, :(field_dict[:window])), :window,
                           Expr(:string, :(field_dict[:window_rule])), :rule,
                           Expr(:string, :(field_dict[:pfcache])), tagged(:cache),
                           Expr(:function,
                                Expr(:call, name, Expr(:(::), field, ftype),
                                     :(w::Option{<:ObsWeights}),
                                     :(window::Option{<:Int_VecInt}),
                                     :(rule::AbstractWindowRule),
                                     :(cache::Option{<:AbstractPartialFitState})),
                                quote
                                    $(relation_check)
                                    assert_nonempty_nonneg_finite_val(w, :w)
                                    assert_nonempty_nonneg_finite_val(window, :window)
                                    return $(Expr(:call,
                                                  Expr(:curly, :new,
                                                       Expr(:call, :typeof, field),
                                                       :(typeof(w)), :(typeof(window)),
                                                       :(typeof(rule)), :(typeof(cache))),
                                                  field, :w, :window, :rule, :cache))
                                end)))
    kwctor = Expr(:function,
                  Expr(:(::),
                       Expr(:call, name,
                            Expr(:parameters, Expr(:kw, Expr(:(::), field, ftype), default),
                                 Expr(:kw, :(w::Option{<:ObsWeights}), nothing),
                                 Expr(:kw, :(window::Option{<:Int_VecInt}), nothing),
                                 Expr(:kw, :(rule::AbstractWindowRule), :(RollingWindow())),
                                 Expr(:kw, :(cache::Option{<:AbstractPartialFitState}),
                                      nothing))), name),
                  Expr(:block, :(return $name($field, w, window, rule, cache))))
    return esc(Expr(:block,
                    Expr(:macrocall, GlobalRef(Core, Symbol("@doc")),
                         LineNumberNode(@__LINE__),
                         windowed_type_doc(name, super, field, ftype, default, noun,
                                           doctest, refs, !isnothing(relation_check)),
                         Expr(:macrocall, Symbol("@propagatable"),
                              LineNumberNode(@__LINE__),
                              Expr(:macrocall, Symbol("@concrete"),
                                   LineNumberNode(@__LINE__), structexpr))), kwctor,
                    defs..., Expr(:export, name)))
end

export FullDeviation, DownsideDeviation
public AbstractCovarianceEstimator, AbstractVarianceEstimator,
       AbstractExpectedReturnsEstimator, AbstractReturnForecastEstimator
