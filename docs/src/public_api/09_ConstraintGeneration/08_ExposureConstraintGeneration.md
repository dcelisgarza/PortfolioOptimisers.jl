```@meta
Description = "Exposure constraint generation, public API of PortfolioOptimisers.jl: AbstractConstraintSpace, FactorSpace, ExposureConstraintEstimator, …"
```

# Exposure constraint generation

```@docs
AbstractConstraintSpace
FactorSpace
ExposureConstraintEstimator
constraint_space_basis
assert_space_constraint
PortfolioOptimisers.rows_needed(::PortfolioOptimisers.AbstractConstraintSpace)
PortfolioOptimisers.space_fit_gaps(::PortfolioOptimisers.AbstractConstraintSpace, ::ReturnsResult)
port_opt_view(space::FactorSpace, i, args...)
port_opt_view(ece::ExposureConstraintEstimator, i, args...)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
