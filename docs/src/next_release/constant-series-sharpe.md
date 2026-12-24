```@meta
Description = "A return series that is constant to round-off has no volatility: its Sharpe ratio is NaN, and a realised factor attribution refuses it."
```

# [A return series that is constant to round-off](@id migration-next-constant-series-sharpe)

The returns of a cash account or of a hedged position can differ in their last digit alone. Before, the standard deviation of such a series was that round-off. Its Sharpe ratio was about `1e16`, and its [`probabilistic_sharpe_ratio`](@ref) was `1`. Now the series has a volatility of zero, as an exactly constant series has. The rule is that of the default test of a mean, [`WildBootstrapMeanTest`](@ref). A series of returns is constant when no entry is further from the mean than the number of entries times `eps` times one plus the largest absolute return. A return is a price ratio less one, so its round-off has the size of the ratio. Cash whose returns come from its prices is thus constant too. For a series of `Float32`, this distance is near `3e-5` for 252 entries, so give the returns of a cash fund as `Float64`. A series with a greater spread keeps its numbers.

**These numbers are now `NaN` for such a series.**

- [`probabilistic_sharpe_ratio`](@ref), [`minimum_track_record_length`](@ref) and [`deflated_sharpe_ratio`](@ref).
- The Sharpe ratio, its standard error and the information ratio of [`performance_summary`](@ref). The information ratio reads the difference from the benchmark, with the round-off of the two series.
- The Sharpe ratio and the autocorrelation of a factor in [`factor_model_summary`](@ref), and the information ratios of [`exposure_ic_summary`](@ref) and of a forecast evaluation.
- The correlation of a factor or of an asset with the portfolio in a realised [`factor_attribution`](@ref).

**One call now raises a `DomainError`.** A realised [`factor_attribution`](@ref) divides by the volatility of the portfolio, so it refuses such a net return series, as it refuses an exactly constant one.
