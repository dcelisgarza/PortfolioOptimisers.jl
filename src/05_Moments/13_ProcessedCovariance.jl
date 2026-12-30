"""
    ProcessedCovariance(;
        ce::StatsBase.CovarianceEstimator = Covariance(),
        custom::Option{<:AbstractMatrixProcessingAlgorithm} = nothing,
        pdm::Option{<:AbstractPositiveDefiniteEstimator} = PositiveDefinite(),
    ) -> PortfolioOptimisersCovariance

    ProcessedCovariance(
        ce::StatsBase.CovarianceEstimator,
        custom::Option{<:AbstractMatrixProcessingAlgorithm},
        pdm::Option{<:AbstractPositiveDefiniteEstimator},
    ) -> PortfolioOptimisersCovariance

Returns a [`PortfolioOptimisersCovariance`](@ref) that projects the covariance matrix to the
positive definite cone and then applies a matrix processing algorithm of the caller. A
[`MatrixProcessing`](@ref) applies the two steps in that order.

[`matrix_processing!`](@ref) in `src/04_MatrixProcessing/04_MatrixProcessing.jl` states what an
[`AbstractMatrixProcessingAlgorithm`](@ref) does to the matrix. [`posdef!`](@ref) in
`src/04_MatrixProcessing/01_PosdefMatrix.jl` states the mathematics of the projection.

# Algorithm

 1. Build a [`MatrixProcessing`](@ref) from `pdm` and `custom`, with `order = (:pdm, :custom)`.
 2. Return a [`PortfolioOptimisersCovariance`](@ref) that holds `ce` and that estimator.

The `order` field sets the composition. `Statistics.cov` runs `ce` first. Then it projects the
matrix onto the positive definite cone, and it applies `custom` last. For the reverse order, build the
[`MatrixProcessing`](@ref) directly.

# Arguments

  - $(arg_dict[:ce])
  - `custom`: The optional matrix processing algorithm that runs after the projection. If `custom` is `nothing`, the projection is the only step.
  - $(arg_dict[:opdm])

# Returns

  - `ce::PortfolioOptimisersCovariance`: The composite estimator that applies `custom` to the matrix that `ce` computes.

# Examples

```jldoctest
julia> ProcessedCovariance()
PortfolioOptimisersCovariance
  ce ┼ Covariance
     │          me ┼ SimpleExpectedReturns
     │             │   w ┴ nothing
     │          ce ┼ GeneralCovariance
     │             │   ce ┼ StatsBase.SimpleCovariance: StatsBase.SimpleCovariance(true)
     │             │    w ┴ nothing
     │   deviation ┼ FullDeviation()
     │           w ┴ nothing
  mp ┼ MatrixProcessing
     │      pdm ┼ PositiveDefinite
     │          │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
     │          │   kwargs ┴ @NamedTuple{}: NamedTuple()
     │       dn ┼ nothing
     │       dt ┼ nothing
     │   custom ┼ nothing
     │    order ┴ Tuple{Symbol, Symbol}: (:pdm, :custom)
```

# Related

  - [`PortfolioOptimisersCovariance`](@ref)
  - [`MatrixProcessing`](@ref)
  - [`AbstractMatrixProcessingAlgorithm`](@ref)
  - [`PositiveDefinite`](@ref)
"""
function ProcessedCovariance(ce::StatsBase.CovarianceEstimator,
                             custom::Option{<:AbstractMatrixProcessingAlgorithm},
                             pdm::Option{<:AbstractPositiveDefiniteEstimator})::PortfolioOptimisersCovariance
    return PortfolioOptimisersCovariance(; ce = ce,
                                         mp = MatrixProcessing(; pdm = pdm, custom = custom,
                                                               order = (:pdm, :custom)))
end
function ProcessedCovariance(; ce::StatsBase.CovarianceEstimator = Covariance(),
                             custom::Option{<:AbstractMatrixProcessingAlgorithm} = nothing,
                             pdm::Option{<:AbstractPositiveDefiniteEstimator} = PositiveDefinite())::PortfolioOptimisersCovariance
    return ProcessedCovariance(ce, custom, pdm)
end

export ProcessedCovariance
