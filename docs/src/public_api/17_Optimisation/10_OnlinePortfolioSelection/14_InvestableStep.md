```@meta
Description = "Investable Step, public API of PortfolioOptimisers.jl: mask_reads_returns, parked_iterate, parked_entries!, resets_parked, book_restart!, unpriced_row_mask, …"
```

# Investable Step

An online step runs on the assets that every reader of the step can price: the assets active at the row, and the assets that the loss, the forecaster or the prior of the set prices. The functions of this page find that mask, take the allocation of a rule onto it, and keep the weight of a removed asset on the iterate of a rule that multiplies its own allocation.

`mask_reads_returns` answers whether the investable mask of a prior reads only the returns and the active mask of the panel. A restart of a first-order rule on a `RiskLoss` then skips the fit of the prior on rows with no gap. A moment estimator of a user that reads another input adds a method that returns `false`.

`parked_iterate` keeps the entry of an asset outside the step on the iterate of a rule, under the relisting rule of the head. A relisting rule of a user implements `parked_entries!`, and `resets_parked` when a running sum holds its seed at such an asset. A restart rule of a user implements `book_restart!`, the start of a step from a book with no mass on the assets in the step.

An unpriced asset rule of a user implements `unpriced_row_mask`, `unpriced_asset_mask` and `unpriced_step_hold!`. The first gives the active mask that the step keeps for the rule. The second acts at a reader that reports the assets that it cannot price, and it throws an `UnpricedAssetHold` to hold the step. The third acts at a mask that leaves out an asset with no report.

```@docs
PortfolioOptimisers.mask_reads_returns
PortfolioOptimisers.parked_iterate
PortfolioOptimisers.parked_entries!
PortfolioOptimisers.resets_parked
PortfolioOptimisers.book_restart!
PortfolioOptimisers.unpriced_row_mask
PortfolioOptimisers.unpriced_asset_mask
PortfolioOptimisers.unpriced_step_hold!
PortfolioOptimisers.UnpricedAssetHold
```
