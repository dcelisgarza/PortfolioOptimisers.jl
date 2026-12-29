```@meta
Description = "Base Risk Constraints, public API of PortfolioOptimisers.jl: scalarise_risk_expression!, risk_constraint_solver, set_risk_constraints!, range_risk_key, …"
```

# Base Risk Constraints

```@docs
scalarise_risk_expression!
risk_constraint_solver(opt::AbstractJuMPOptimisationEstimator)
set_risk_constraints!(model::JuMP.Model, r::AbstractRiskMeasure, opt::Union{AbstractJuMPOptimisationEstimator, AbstractProgrammeAllocationSet}, pr::AbstractPriorResult, pl::Option{<:PlC_VecPlC}, fees::Option{<:Fees}, b1::Option{<:MatNum} = nothing; kwargs...)
set_risk_constraints!(model::JuMP.Model, i::Any, r::AbstractRangeRiskMeasure, opt::RiskConstraintOwner, pr::AbstractPriorResult, args...; kwargs...)
range_risk_key
set_risk_bounds_and_expression!
```
