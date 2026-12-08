```@meta
Description = "Migration: the unpriced asset rule of an online head, and a hold where a reader of a programme set leaves no asset."
```

# [The unpriced asset rule of an online head](@id migration-next-unpriced-asset-rule)

An `OnlinePortfolioSelection` head has the new field `unpriced`, which decides what a step does when a reader of the step cannot price an asset that the panel marks active. `DropUnpricedAsset()`, the default, trades the step without the asset, as the previous release did. `HoldWholeStep()` holds the whole step instead. Runs with the default rule do not move, except the hold below.

- **The positional constructor of `OnlinePortfolioSelection`** takes `unpriced` after `restart`: `OnlinePortfolioSelection(alg, set, w0, relist, restart, unpriced, fees, fb, x_src, strict, cache)`. A call with the old ten arguments raises a `MethodError`. The keyword constructor takes `unpriced = DropUnpricedAsset()` by default, so a call with keywords does not change.
- **A step whose readers of a programme set leave no asset holds.** The previous release raised an `IsEmptyError` out of the head in the middle of a run in two cases: the exposure rows of the set covered no asset that the rule keeps, as at a row at which every other asset departs and an asset lists, and the prior of the set priced no asset of the mask of the rule. The step is now a held step, as for a programme that does not solve, and the fold goes on.
- **`PortfolioOptimisers.allocation_set_priced_mask` and `PortfolioOptimisers.exposure_fit_mask`** raise a `NoInvestableAssetError` when no asset stays, where they raised an `IsEmptyError`, as a graph reader and a distance reader already did. A batch head with the block of such a set in its `blocks` gives an `OptimisationFailure` on it, so its fallback answers. Catch `NoInvestableAssetError` where you caught `IsEmptyError`.
