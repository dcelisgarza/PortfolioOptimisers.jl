```@meta
Description = "Sharpe ratio inference, public API of PortfolioOptimisers.jl: probabilistic_sharpe_ratio, minimum_track_record_length, expected_max_sharpe_ratio, …"
```

# Sharpe ratio inference

```@docs
probabilistic_sharpe_ratio
minimum_track_record_length
expected_max_sharpe_ratio
deflated_sharpe_ratio(x::VecNum_MatNum, srs::VecNum; rf::Number = 0, n_trials::Option{<:Number} = nothing, constant::AbstractConstantSeriesRule = PriceRatioRoundOff())
implied_independent_trials
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
