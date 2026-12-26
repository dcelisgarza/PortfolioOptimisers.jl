```@meta
Description = "Hierarchical Risk Parity, private API of PortfolioOptimisers.jl: hierarchical_risk_parity_td_defaults, split_factor_weight_constraints, bisected_parts, …"
```

# Hierarchical Risk Parity: private API

```@docs
hierarchical_risk_parity_td_defaults
split_factor_weight_constraints(alpha::Number, wb::WeightBounds, w::VecNum, lc::VecNum, rc::VecNum)
bisected_parts
split_part!
split_part_levels!
hrp_scalarised_risk
hrp_weights
hrp_levels
PortfolioOptimisers.bind_data_benchmark(::HierarchicalRiskParity, ::ReturnsResult)
```
