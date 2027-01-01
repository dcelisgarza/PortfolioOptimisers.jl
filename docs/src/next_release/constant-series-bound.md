```@meta
Description = "The next release of PortfolioOptimisers.jl: a constant series rule gives a bound, a cash portfolio has an infinite ratio, and equal values have no shape."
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

A risk measure of your own reads the bound of a deviation. When its value has another unit, such as a squared return, give `PortfolioOptimisers.risk_round_off` a method for it. The function is public now, as `round_off_bound` is.

**These functions have the new keyword `constant`.** `expected_ratio`, `expected_risk_ret_ratio`, `expected_sric`, `expected_risk_ret_sric`, `cross_sectional_regression_r2`, `cross_sectional_regression_adjusted_r2` and their two plot functions take a constant series rule. The default is `PriceRatioRoundOff()`.

**The ratio of a cash portfolio is infinite.** The returns of a cash account differ in their last digits. Its risk was a number near 1e-17, so `expected_ratio`, `expected_sric` and the four ratio measures gave a number near 1e13. Now a risk of round-off is zero. The ratio is `Inf` for a return above the risk-free rate, `-Inf` below it, and `NaN` when the two agree. A `RiskRatio` of two risks that are round-off is `NaN`. The ratio of a portfolio with a real risk does not move. A rank of portfolios by their ratio can put cash first, so give `rf` the rate of the cash account.

**Cash has no Sortino ratio at its own rate, and no Calmar ratio from a drawdown of round-off.** `performance_summary` gave a large number for each, and now gives `NaN`, as it does for the Sharpe ratio. A constant loss keeps its Calmar ratio, because its drawdown is real.

**Four ratio measures have a last field `constant`.** They are `ExpectedReturnRiskRatio`, `MeanReturnRiskRatio`, `RiskRatio` and `NonOptimisationRiskRatio`. A call by position needs the new argument, for example `PriceRatioRoundOff()`. A call by keywords does not change.

**A forecast that is flat to round-off has no book.** `forecast_portfolio` gives weights of zero to a date at which the forecasts of all assets agree to their last digits. Before, such a date had a long and short book of 200 % gross. The `:rank` book under `ties = :ordinal` also gave that book to forecasts that are exactly equal, in the order of the assets, and now gives zero. The rank coefficients under `ties = :ordinal` do not change.

**Equal values have no shape and no R².** When the returns of a date agree to round-off, `cross_sectional_regression_r2` and `cross_sectional_regression_adjusted_r2` give `NaN`. So do `idio_skewness` and `idio_kurtosis` when the standardised returns agree. A factor whose information coefficient is the same at each date to round-off has an `ic_ir` and a `t_stat` of `NaN`. Each of them was a number that only round-off made.

**Cash from prices takes no part in a rule.** `AntiCorrelation` and `CorrelationMatch` give a correlation of zero to an asset or a window that is constant to round-off. The tail decays `HillTailDecay` and `RadialTailDecay`, and the radii `ConcentrationRadius`, `DimensionalRateRadius` and `DualNormRadius`, leave the asset out, as they did for an exact constant. They also leave it out when a shrunk covariance matrix gives it a variance. So their results move when the universe holds such an asset.

**These seven rules have a last field `constant`** for the constant series rule. A call by position needs the new argument, for example `HillTailDecay(12, PriceRatioRoundOff())`. A call by keywords does not change.
