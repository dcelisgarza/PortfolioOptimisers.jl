```@meta
Description = "Conditional X at Risk, private API of PortfolioOptimisers.jl: resolve_deferred_quantities, conditional_tail_loss!, conditional_tail_parts!, …"
```

# Conditional X at Risk: private API

```@docs
resolve_deferred_quantities(x::DistributionallyRobustConditionalValueatRisk, pr::AbstractPriorResult)
resolve_deferred_quantities(x::DistributionallyRobustConditionalValueatRiskRange, pr::AbstractPriorResult)
resolve_deferred_quantities(x::DistributionallyRobustConditionalDrawdownatRisk, pr::AbstractPriorResult)
conditional_tail_loss!
conditional_tail_parts!
ordered_tail_parts
infinite_tail_loss
infinite_tail_range
tail_probabilities
zero_round_off_masses
infinite_term_sum
```
