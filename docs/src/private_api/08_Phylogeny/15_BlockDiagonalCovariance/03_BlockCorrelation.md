```@meta
Description = "Block correlation, private API of PortfolioOptimisers.jl: shared_row_sample, shared_rows!, shares_every_row, refit_estimator, link_cutoffs, …"
```

# Block correlation: private API

These helpers select the observations that a pair or a block shares, and refit the covariance estimator on them.

```@docs
PortfolioOptimisers.shared_row_sample
PortfolioOptimisers.shared_rows!
PortfolioOptimisers.shares_every_row
PortfolioOptimisers.refit_estimator
PortfolioOptimisers.link_cutoffs
PortfolioOptimisers.sample_row_count
PortfolioOptimisers.joint_rows
PortfolioOptimisers.refit_pairs
PortfolioOptimisers.failed_joint_fit!
PortfolioOptimisers.unfitted_pairs!
PortfolioOptimisers.in_one_group
PortfolioOptimisers.stated_correlation
PortfolioOptimisers.shared_row_correlation
PortfolioOptimisers.centring_pair_step
PortfolioOptimisers.refit_correlation
PortfolioOptimisers.refit_keywords
PortfolioOptimisers.asset_keywords
```
