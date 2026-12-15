```@meta
Description = "Risk budgeting, private API of PortfolioOptimisers.jl: AbstractResolvedRiskBudgeting, RiskBudgetingFormulation, RiskBudgetingAlgorithm, …"
```

# Risk budgeting: private API

```@docs
AbstractResolvedRiskBudgeting
RiskBudgetingFormulation
RiskBudgetingAlgorithm
ResolvedFactorRiskBudgeting
ResolvedAssetRiskBudgeting
risk_budgeting_td_defaults
risk_budget_universe_key
risk_budgeting_scale_floor
unscaled_weights
unscaled_book_estimate
scale_ceiling(::JuMP.Model, ::RiskBudgeting, ::ResolvedJuMPOptimiser, ::AbstractResolvedRiskBudgeting)
_set_risk_budgeting_constraints!(model::JuMP.Model, rb::RiskBudgeting, w::VecJuMPScalar; strict::Bool = false)
set_risk_budgeting_constraints!
set_rb_mip_w!
PortfolioOptimisers.reader_frames(::FactorRiskBudgeting, ::AbstractString, ::Bool)
```
