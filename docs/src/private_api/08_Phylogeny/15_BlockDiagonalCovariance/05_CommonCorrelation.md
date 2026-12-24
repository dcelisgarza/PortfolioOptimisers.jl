```@meta
Description = "Common correlation, private API of PortfolioOptimisers.jl: leave_unfitted, fill_correlation!, complete_block!, common_correlation, write_unfitted!."
```

# Common correlation: private API

These helpers leave the unfitted pairs of a block out, reduce the correlations of the others, and write the result.

```@docs
PortfolioOptimisers.leave_unfitted
PortfolioOptimisers.fill_correlation!
PortfolioOptimisers.complete_block!
PortfolioOptimisers.common_correlation
PortfolioOptimisers.write_unfitted!
```
