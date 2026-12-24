```@meta
Description = "Common correlation, private API of PortfolioOptimisers.jl: leave_unfitted, fill_correlation!, complete_block!, common_correlation, unfitted_rule, …"
```

# Common correlation: private API

These helpers leave the unfitted pairs of a block out, reduce the correlations of the others, and write the result.

```@docs
PortfolioOptimisers.leave_unfitted
PortfolioOptimisers.fill_correlation!
PortfolioOptimisers.complete_block!
PortfolioOptimisers.common_correlation
PortfolioOptimisers.unfitted_rule
PortfolioOptimisers.write_unfitted!
```
