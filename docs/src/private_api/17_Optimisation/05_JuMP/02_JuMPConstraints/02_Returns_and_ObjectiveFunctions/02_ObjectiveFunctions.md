```@meta
Description = "Objective functions, private API of PortfolioOptimisers.jl: MaximumElementReturn, zero_return_expression_flag, assert_no_return_objective_compatibility, …"
```

# Objective functions: private API

```@docs
MaximumElementReturn
zero_return_expression_flag
assert_no_return_objective_compatibility
assert_return_term_required
set_maximum_ratio_factor_variables!
maximum_ratio_normalisation
set_maximum_ratio_normalisation!
set_maximum_ratio_scale_floor!
book_size_estimate
return_characteristic
tangency_sums
tangency_excess_estimate
tangency_risk_scale
may_take_risk_form
maximum_ratio_scale_ceiling
ratio_excess_bound
scale_ceiling(::JuMP.Model, ::RiskJuMPOptimisationEstimator, ::Any, ::Nothing)
add_penalty_to_objective!
set_portfolio_objective_function!
```
