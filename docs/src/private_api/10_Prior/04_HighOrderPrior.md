```@meta
Description = "High Order Prior, private API of PortfolioOptimisers.jl: block_vec_pq, elimination_matrix, summation_matrix, dup_elim_sum_matrices, duplication_matrix, …"
```

# High Order Prior: private API

```@docs
block_vec_pq
elimination_matrix
summation_matrix
dup_elim_sum_matrices
duplication_matrix
dup_elim_sum_view(args...)
dup_elim_sum_view(::MatNum, n)
PortfolioOptimisers.assemble_high_order_prior
PortfolioOptimisers.comoment_step
PortfolioOptimisers.folds_comoment
PortfolioOptimisers.fold_comoment
PortfolioOptimisers.high_order_moment_counts
PortfolioOptimisers.high_order_observation_count
PortfolioOptimisers.scenario_rows
PortfolioOptimisers.scenario_keywords
PortfolioOptimisers.assert_comoments_cover_an_asset
PortfolioOptimisers.read_comoment
PortfolioOptimisers.high_order_rows_message
PortfolioOptimisers.high_order_no_asset_prior
PortfolioOptimisers.comoment_no_asset_message
PortfolioOptimisers.comoment_investable
PortfolioOptimisers.assert_matched_coverage
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
