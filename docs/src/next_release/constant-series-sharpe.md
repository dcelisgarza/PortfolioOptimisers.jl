```@meta
Description = "A return series that is constant to round-off has no volatility: its Sharpe ratio is NaN, a realised factor attribution refuses it, and a rule of its own type decides."
```

# [A return series that is constant to round-off](@id migration-next-constant-series-sharpe)

The returns of a cash account can differ in their last digits alone. Before, the standard deviation of such a series was that round-off. Its Sharpe ratio was about `1e16`, and its [`probabilistic_sharpe_ratio`](@ref) was `1`. Now the series has a volatility of zero, as an exactly constant series has.

**These numbers are now `NaN` for such a series.**

- [`probabilistic_sharpe_ratio`](@ref), [`minimum_track_record_length`](@ref) and [`deflated_sharpe_ratio`](@ref).
- The Sharpe ratio, its standard error and the information ratio of [`performance_summary`](@ref). The information ratio reads the difference from the benchmark, with the round-off of the two series.
- The Sharpe ratio and the autocorrelation of a factor in [`factor_model_summary`](@ref), and the information ratios of [`exposure_ic_summary`](@ref) and of a forecast evaluation.
- The t-statistic of such a trial in [`multiple_testing_hurdle`](@ref), when its returns come from prices. The trial is not tested, and it no longer counts in `p0` as a fraction.
- The correlation of a factor, of an asset or of a component with the portfolio in a realised [`factor_attribution`](@ref).

**One call now raises a `DomainError`.** A realised [`factor_attribution`](@ref) divides by the volatility of the portfolio, so it refuses such a net return series, as it refuses an exactly constant one.

**A rule decides which series is constant.** Each of these functions takes it in the new keyword `constant`, and so do [`forecast_portfolio`](@ref), [`forecast_quantile_spread`](@ref), [`forecast_evaluation_summary`](@ref), [`forecast_holding_period`](@ref) and [`forecast_decay`](@ref). The exception is [`exposure_ic_summary`](@ref), which reads coefficients and not returns. It takes the bound of [`mean_test`](@ref).

| Rule | A series is constant when no entry is further from the mean than | Use |
| --- | --- | --- |
| [`PriceRatioRoundOff`](@ref), the default | `eps * (n * max(abs(r)) + 3)` | Every series of returns |
| [`EntryCountRoundOff`](@ref) | `eps * n * (max(abs(r)) + 1)` | A book that multiplies a cash account |

Here `n` is the number of entries, `r` holds the returns and `eps` is the round-off of their number type. A return is a price ratio less one, so its round-off has the size of the ratio. Two rounded prices and one division give the 3. The error of the mean grows with the number of entries. The factor `n * eps` stops at one half, so a very long series in a short number type keeps its volatility. [`mean_test`](@ref) takes the same limit. In `Float32` it starts at 4.2 million entries, and there a coefficient series that had no t-statistic can now have one.

**A `PerformanceSummaryResult` records the rule.** It has a new field `constant` after `rf`, and `DataFrame(ps)` writes it as metadata of the table. When you build a [`PerformanceSummaryResult`](@ref) by hand, give it:

| Constructor | Before | Now |
| --- | --- | --- |
| Positional | 29 arguments | 30 arguments, `constant` after `rf` |
| Keyword | No `constant` | `constant` is required, as `ppy`, `alpha`, `compound` and `rf` are |

**The figures take the keywords of their tables.** [`plot_forecast_evaluation_summary`](@ref) takes `constant`, `mt`, `align` and `paired`, and passes them to [`forecast_evaluation_summary`](@ref). [`plot_forecast_portfolio_by_holding_period`](@ref), [`plot_forecast_portfolio_decay`](@ref), [`plot_forecast_ic_by_holding_period`](@ref) and [`plot_forecast_ic_decay`](@ref) take `constant` and `mt`. Before, the chart took such a keyword and ignored it. [`plot_performance_summary`](@ref) and [`plot_factor_model_summary`](@ref) take `constant` too.

**The default does not see every hedge.** A position of 11 in one cash account and of -10 in another multiplies the round-off of each account. Its Sharpe ratio is still a ratio of round-off under the default. Give `constant = EntryCountRoundOff()` for such a book:

```julia
performance_summary(r; constant = EntryCountRoundOff())
```

The second rule misses a leveraged hedge over few entries too, near 12 and below. In `Float32` it reaches ordinary series, because its distance grows with the number of entries. The distance is a return of `3e-5` for 252 entries, `3e-4` for 2500 and `1.2e-2` for 98000. Ten years of daily returns of a treasury bill fund then have a volatility of zero. Compute the returns in `Float64` from the prices for this rule. A conversion of `Float32` returns to `Float64` keeps the round-off of `Float32`, and then no rule sees a cash account.

A series with a greater spread keeps its numbers. For a rule of your own, add a subtype of [`AbstractConstantSeriesRule`](@ref) and a method of [`is_round_off_spread`](@ref).
