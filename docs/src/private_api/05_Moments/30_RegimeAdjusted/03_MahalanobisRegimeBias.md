```@meta
Description = "Mahalanobis regime bias, private API of PortfolioOptimisers.jl: MahalanobisBiasGrid, MahalanobisBiasNodes, PortfolioBiasStore, MahalanobisBiasStore, …"
```

# [Mahalanobis regime bias: private API](@id private-api-mahalanobis-regime-bias)

## Types

```@docs
MahalanobisBiasGrid
MahalanobisBiasNodes
PortfolioBiasStore
MahalanobisBiasStore
```

## Functions

```@docs
lagrange_stencil
chebyshev_stencil
stencil_table
mahalanobis_value_stencil
mahalanobis_integral_stencil
mahalanobis_bias_grid
stencil_dot
mahalanobis_lattice
mahalanobis_pair_differences!
mahalanobis_transform
mahalanobis_level_step!
gauss_legendre_rule
mahalanobis_q_integral!
inverse_wishart_bias
mahalanobis_bias_saturation
mahalanobis_bias_nodes
mahalanobis_regime_bias!
regime_bias_store
variance_noise_bias!
```
