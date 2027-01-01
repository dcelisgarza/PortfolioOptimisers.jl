```@meta
Description = "The next release of PortfolioOptimisers.jl: a constant series rule gives a bound, and the ratio of a cash portfolio is infinite and not a large number."
```

# [The bound of a constant series](@id migration-next-constant-series-bound)

**A rule of your own gives a bound.** A subtype of `AbstractConstantSeriesRule` had a method of `is_round_off_spread`, which returned `true` or `false`. Now it has a method of `round_off_bound`, which returns the largest deviation from the mean that is round-off. A ratio needs the number, because it compares a risk and not a series.

```julia
struct AbsoluteDistance{T} <: PortfolioOptimisers.AbstractConstantSeriesRule
    tol::T
end

# Before
function PortfolioOptimisers.is_round_off_spread(rule::AbsoluteDistance, d::Number,
                                                 a::Number, c::Number, n::Integer)
    return d <= rule.tol
end

# Now
function PortfolioOptimisers.round_off_bound(rule::AbsoluteDistance, a::Number, c::Number,
                                             n::Integer)
    return rule.tol
end
```

**The ratio of a cash portfolio is infinite.** The returns of a cash account differ in their last digits. Its risk was a number near 1e-17, so `expected_ratio`, `expected_sric` and the four ratio measures gave a number near 1e13. Now a risk of round-off is zero. The ratio is `Inf` for a return above the risk-free rate, `-Inf` below it, and `NaN` when the two agree. A `RiskRatio` of two risks that are round-off is `NaN`. The ratio of a portfolio with a real risk does not move. A rank of portfolios by their ratio can put cash first, so give `rf` the rate of the cash account.

**Cash has no Sortino ratio at its own rate, and no Calmar ratio from a drawdown of round-off.** `performance_summary` gave a large number for each, and now gives `NaN`, as it does for the Sharpe ratio. A constant loss keeps its Calmar ratio, because its drawdown is real.

**Four ratio measures have a last field `constant`.** They are `ExpectedReturnRiskRatio`, `MeanReturnRiskRatio`, `RiskRatio` and `NonOptimisationRiskRatio`. A call by position needs the new argument, for example `PriceRatioRoundOff()`. A call by keywords does not change.
