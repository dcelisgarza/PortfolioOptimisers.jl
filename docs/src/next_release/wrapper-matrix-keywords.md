```@meta
Description = "With dims = 2, a covariance estimator that wraps another one takes the masks, the implied volatilities and the mean in the orientation of the returns."
```

# [The keywords of a covariance wrapper with `dims = 2`](@id migration-next-wrapper-matrix-keywords)

A [`PortfolioOptimisersCovariance`](@ref), a [`GeodesicShrinkageCovariance`](@ref), a [`GraphicalLassoCovariance`](@ref) and an [`ImpliedVolatility`](@ref) pass the keywords of a call to their inner estimator. With `dims = 2` they turned the returns and left most of the keywords as they were. A mask or an `iv` that you gave in the orientation of the returns then raised a `DimensionMismatch`. With as many observations as assets, it gave a wrong number with no message. They now turn these keywords with the returns, in `cov`, `cor`, `var`, `std` and `variance_series`.

**This call now raises.** Before, a call with `dims = 2` worked only when you gave the keyword as `observations × assets`, against the orientation of `X`. That call now raises a `DimensionMismatch`. With as many observations as assets, it gives another number. Give the keyword in the orientation of `X`. For example, `X` and `iv` are both `observations × assets` here. Change this call:

```julia
ce = PortfolioOptimisersCovariance(;
                                   ce = ImpliedVolatility(; ppy = 252,
                                                          alg = ImpliedVolatilityPremium()))
cov(ce, X'; dims = 2, iv = iv, ivpa = 1.2)
```

to this one:

```julia
cov(ce, X'; dims = 2, iv = iv', ivpa = 1.2)
```

The table gives the keywords that change. With `dims = 1`, no call changes.

| Estimator | Keywords |
| --- | --- |
| `PortfolioOptimisersCovariance` | `iv`, `estimation_mask`, and `active_mask` beside an asset panel |
| `GeodesicShrinkageCovariance`, `GraphicalLassoCovariance` | `iv`, `active_mask`, `estimation_mask` |
| `ImpliedVolatility` | `active_mask` with no asset panel, `estimation_mask`. It turned `iv` before |

A `mean` of `1 × assets` keeps its result, and a `mean` of `assets × 1` now works too.

The `variance_series` of an `ImpliedVolatility` over an asset panel now gives the variance at each row, under [`ImpliedVolatilityPremium`](@ref). It still raises a `DomainError` under [`ImpliedVolatilityRegression`](@ref), the default, because its first rows hold too few observations for the regression. A `PortfolioOptimisersCovariance` or a `GeodesicShrinkageCovariance` over an `ImpliedVolatility` still raises an `IsNonFiniteError` at the first row, where the correlations are not finite. So does a `GraphicalLassoCovariance` whose penalty covers the variances.
