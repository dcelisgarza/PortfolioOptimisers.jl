```@meta
Description = "Investable Step, public API of PortfolioOptimisers.jl: mask_reads_returns."
```

# Investable Step

An online step runs on the assets that every reader of the step can price: the assets active at the row, and the assets that the loss, the forecaster or the prior of the set prices. The functions of this page find that mask, take the allocation of a rule onto it, and keep the weight of a removed asset on the iterate of a rule that multiplies its own allocation.

`mask_reads_returns` answers whether the investable mask of a prior reads only the returns and the active mask of the panel. A restart of a first-order rule on a `RiskLoss` then skips the fit of the prior on rows with no gap. A moment estimator of a user that reads another input adds a method that returns `false`.

```@docs
PortfolioOptimisers.mask_reads_returns
```
