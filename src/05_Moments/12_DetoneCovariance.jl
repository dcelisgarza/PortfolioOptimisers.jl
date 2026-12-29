"""
    DetoneCovariance(;
        ce::StatsBase.CovarianceEstimator = Covariance(),
        dt::AbstractDetoneEstimator = Detone(),
        pdm::Option{<:AbstractPositiveDefiniteEstimator} = PositiveDefinite(),
    ) -> PortfolioOptimisersCovariance

    DetoneCovariance(
        ce::StatsBase.CovarianceEstimator,
        dt::AbstractDetoneEstimator,
        pdm::Option{<:AbstractPositiveDefiniteEstimator},
    ) -> PortfolioOptimisersCovariance

Returns a [`PortfolioOptimisersCovariance`](@ref) that projects the covariance matrix to the
positive definite cone and then detones it. A [`MatrixProcessing`](@ref) applies the two steps in
that order.

[`detone!`](@ref) in `src/04_MatrixProcessing/03_Detone.jl` states the mathematics of the detoning
step. [`posdef!`](@ref) in `src/04_MatrixProcessing/01_PosdefMatrix.jl` states the mathematics of
the projection.

# Algorithm

 1. Build a [`MatrixProcessing`](@ref) from `pdm` and `dt`, with `order = (:pdm, :dt)`.
 2. Return a [`PortfolioOptimisersCovariance`](@ref) that holds `ce` and that estimator.

The `order` field sets the composition. `Statistics.cov` runs `ce` first. Then it projects the
matrix onto the positive definite cone, and it detones the matrix last. For the reverse order,
build the [`MatrixProcessing`](@ref) directly.

# Arguments

  - $(arg_dict[:ce])
  - $(arg_dict[:dt])
  - $(arg_dict[:opdm])

# Returns

  - `ce::PortfolioOptimisersCovariance`: The composite estimator that detones the matrix that `ce` computes.

# Examples

```jldoctest
julia> DetoneCovariance()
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
     │       dt ┼ Detone
     │          │   pdm ┼ PositiveDefinite
     │          │       │      alg ┼ UnionAll: NearestCorrelationMatrix.Newton
     │          │       │   kwargs ┴ @NamedTuple{}: NamedTuple()
     │          │     n ┴ Int64: 1
     │   custom ┼ nothing
     │    order ┴ Tuple{Symbol, Symbol}: (:pdm, :dt)
```

# Related

  - [`PortfolioOptimisersCovariance`](@ref)
  - [`MatrixProcessing`](@ref)
  - [`Detone`](@ref)
  - [`PositiveDefinite`](@ref)
"""
function DetoneCovariance(ce::StatsBase.CovarianceEstimator, dt::AbstractDetoneEstimator,
                          pdm::Option{<:AbstractPositiveDefiniteEstimator})::PortfolioOptimisersCovariance
    return PortfolioOptimisersCovariance(; ce = ce,
                                         mp = MatrixProcessing(; pdm = pdm, dt = dt,
                                                               order = (:pdm, :dt)))
end
function DetoneCovariance(; ce::StatsBase.CovarianceEstimator = Covariance(),
                          dt::AbstractDetoneEstimator = Detone(),
                          pdm::Option{<:AbstractPositiveDefiniteEstimator} = PositiveDefinite())::PortfolioOptimisersCovariance
    return DetoneCovariance(ce, dt, pdm)
end

export DetoneCovariance
