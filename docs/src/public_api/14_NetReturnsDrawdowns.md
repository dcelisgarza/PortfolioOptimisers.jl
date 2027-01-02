```@meta
Description = "Net returns drawdowns, public API of PortfolioOptimisers.jl: AbstractWeightsSource, AbstractPreviousWeightsSource, SelfFinancingDrift, DriftedWeights, …"
```

# Net returns drawdowns

The functions below compute the returns of a portfolio net of fees, the returns of each asset position, the turnover, the cumulative returns and the drawdowns. The types below state how the weights move between two rebalances.

```@docs
AbstractWeightsSource
AbstractPreviousWeightsSource
SelfFinancingDrift
DriftedWeights
TargetWeights
RealisedWeights
HeldWeightsResult
held_weights_drift
calc_net_returns(w::VecNum, X::MatNum, args...)
calc_net_returns(w::MatNum, X::MatNum, fees::Option{<:Fees} = nothing, imsk::Option{<:BitVector} = nothing)
calc_net_returns(w::VecVecNum, X::MatNum, fees, wd::AbstractWeightDrift, obs = nothing)
calc_net_asset_returns
calc_turnover
cumulative_returns
drawdowns
```
