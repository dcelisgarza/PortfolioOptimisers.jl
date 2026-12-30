```@meta
Description = "Effective trials, public API of PortfolioOptimisers.jl: AbstractEffectiveTrialsEstimator, MatchedMaximumTrials, AllTrials, MeanCorrelationTrials, …"
```

# Effective trials

The number of trials of a search, for the benchmark of a Sharpe ratio that the search selects. Each type is one rule for the count, and [`number_effective_trials`](@ref) applies it to the returns of the trials.

```@docs
AbstractEffectiveTrialsEstimator
MatchedMaximumTrials
AllTrials
MeanCorrelationTrials
NyholtTrials
LiJiTrials
GalweyTrials
CentredGalweyTrials
number_effective_trials
deflated_sharpe_ratio(x::VecNum_MatNum, R::MatNum; rf::Number = 0, n_trials::Union{Number, AbstractEffectiveTrialsEstimator} = MatchedMaximumTrials(), constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
