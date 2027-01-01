```@meta
Description = "X at Risk, private API of PortfolioOptimisers.jl: AbstractValueatRiskFormulation, CholRM, compute_value_at_risk_z, compute_value_at_risk_cz, …"
```

# X at Risk: private API

```@docs
AbstractValueatRiskFormulation
CholRM
compute_value_at_risk_z
compute_value_at_risk_cz
gain_tail_distribution
resolve_deferred_quantities(x::ValueatRisk, pr::AbstractPriorResult)
resolve_deferred_quantities(x::ValueatRiskRange, pr::AbstractPriorResult)
absolute_drawdown_vec
absolute_drawdown_limit!
relative_drawdown_vec(x::VecNum)
relative_drawdown_limit!
infinite_return_drawdowns!
infinite_peak_drawdown!
mip_var_bounds
assert_quantile_level
best_positive_weight_loss
empirical_value_at_risk
```
