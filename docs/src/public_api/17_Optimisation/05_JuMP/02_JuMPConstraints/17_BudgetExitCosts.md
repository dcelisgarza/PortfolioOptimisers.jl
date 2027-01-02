```@meta
Description = "Budget exit costs, public API of PortfolioOptimisers.jl: port_opt_view."
```

# Budget exit costs

A cost budget prices the trades that the optimiser chooses. When a cut takes a held asset out of the universe of a fit, the model has no variable for its sale. The view of the budget at the cut charges the sale as a constant.

```@docs
port_opt_view(bgt::BudgetCosts, i::Union{PortfolioOptimisers.InvestableIndex, PortfolioOptimisers.SurvivorIndex}, args...)
```
