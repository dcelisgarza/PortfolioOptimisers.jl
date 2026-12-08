```@meta
Description = "Online Selection Rules, public API of PortfolioOptimisers.jl: AbstractRelistingAlgorithm, ResumeRelisting, ResetRelisting, ZeroRelisting, …"
```

# Online Selection Rules

This page has the relisting rules, the restart rules and the unpriced asset rules of the head, the two benchmark rules, the online Newton step, passive aggressive mean reversion and the expert mixture. `ResumeRelisting`, `ResetRelisting` and `ZeroRelisting` decide what an asset gets when it lists again, `UniformRestart` and `StartAllocationRestart` decide where a step starts when every asset of the book departs, and `DropUnpricedAsset` and `HoldWholeStep` decide whether a step trades without an active asset that a reader cannot price, or holds.
`BuyAndHold` never trades after the start, so its weights drift with the market. `ConstantRebalancedPortfolio` trades back to the same weights after every price move. `NewtonStep` takes a second-order step on the log wealth. `PassiveAggressiveMeanReversion` moves the weights as little as possible, so that their return on the last price relatives is at most `eps`. `LinearSlack` and `QuadraticSlack` cap the size of that step in two ways, and `slack = nothing` takes the full step. `ExpertMixture` combines the weights of several rules, the experts, with a weighting that is itself a rule, and `OwnPoint` and `BlendPoint` choose where its first-order experts compute their gradient. `UniversalPortfolio` is the expert mixture that weights sampled constant rebalanced portfolios by their wealth.

```@docs
PortfolioOptimisers.AbstractRelistingAlgorithm
ResumeRelisting
ResetRelisting
ZeroRelisting
PortfolioOptimisers.AbstractBookRestart
UniformRestart
StartAllocationRestart
PortfolioOptimisers.AbstractUnpricedAssetAlgorithm
DropUnpricedAsset
HoldWholeStep
BuyAndHold
ConstantRebalancedPortfolio
NewtonStep
PortfolioOptimisers.AbstractPassiveAggressiveSlack
LinearSlack
QuadraticSlack
PortfolioOptimisers.passive_aggressive_step
PassiveAggressiveMeanReversion
OwnPoint
BlendPoint
ExpertMixture
UniversalPortfolio
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
