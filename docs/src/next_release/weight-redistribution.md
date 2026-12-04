```@meta
Description = "Migration notes: the rule for the weight of an asset with no price is a weight redistribution rule"
```

# [The rule for the weight of an asset with no price is a weight redistribution rule](@id migration-next-weight-redistribution)

The family that moves the target weight of an asset with no price in a finite allocation has a general name. A rule of the family reads a mask of assets, and moves the weight of each masked asset to the other assets of its side. A finite allocation gives it the mask of its assets with a `NaN` price, as before. The numbers do not change.

| Previous release | This release |
| --- | --- |
| `PortfolioOptimisers.AbstractUnpricedWeightAlgorithm` | `PortfolioOptimisers.AbstractWeightRedistributionAlgorithm` |
| `PortfolioOptimisers.unpriced_weights` | `PortfolioOptimisers.redistribute_weights` |
| The keyword and field `upw` of `FiniteAllocationInput` | `wr` |
| The internal alias `UnpricedAlg_Func` | `RedistributionAlg_Func` |
| The internal function `unpriced_side_weight` | `redistribution_side_weight` |
| The internal function `assert_unpriced_rule` | `assert_redistribution_rule` |

`ProportionalRedistribution`, `EvenRedistribution`, `AssetRedistribution` and `SideRedistribution` keep their names.

The previous release:

```julia
fai = FiniteAllocationInput(; w = w, prices = prices, upw = ProportionalRedistribution())
```

This release:

```julia
fai = FiniteAllocationInput(; w = w, prices = prices, wr = ProportionalRedistribution())
```

- **The keyword `upw`** of `FiniteAllocationInput` raises a `MethodError`. Write `wr`. A positional call does not change.
- **The field `upw`** is the field `wr`. Code that reads `fai.upw` reads `fai.wr`.
- **The show** of a `FiniteAllocationInput` prints the row `wr` in place of the row `upw`.
- **The message** of the `ArgumentError` that a rule with a wrong answer raises names a masked asset, where it named an unpriced asset.
- **A rule of your own** subtypes `PortfolioOptimisers.AbstractWeightRedistributionAlgorithm`. Its call method does not change.
