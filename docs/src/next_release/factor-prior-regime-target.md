```@meta
Description = "The default factor covariance of a CrossSectionalFactorPrior calibrates its regime multiplier with the Mahalanobis distance of the factor returns."
```

# [The regime target of the default factor covariance](@id migration-next-factor-prior-regime-target)

**The default fit of a `CrossSectionalFactorPrior` moves.** The covariance of its default factor prior now takes `regime_target = MahalanobisTarget()`. It took `PortfolioTarget()`, the default of `RegimeAdjustedExpWeightedCovariance`, which stays as it is. The regime multiplier scales the whole factor covariance, so `f_pr.sigma`, the systematic part of `sigma`, and a `lambda` or a `c` that reads the factor moments all move. The expected factor returns do not move. A prior whose `pe` you state does not move either.

To keep the old numbers, state the old target:

```julia
CrossSectionalFactorPrior(; factors = factors,
                          pe = EmpiricalPrior(; me = ExpWeightedExpectedReturns(),
                                              ce = RegimeAdjustedExpWeightedCovariance(;
                                                                                       centring = PreCentred(),
                                                                                       regime_target = PortfolioTarget())))
```

**Why the target changed.** `PortfolioTarget()` reads one portfolio of the factors, and that portfolio depends on the member that a constrained family of factors drops. So the multiplier depended on the dropped member, and `lambda` did too. The Mahalanobis distance reads every direction of the factor returns and does not depend on the basis. Where the weights of the family condition are constant, `lambda` is now the same for each dropped member. Where the weights move, each dropped member gives its own factor series, and a small difference stays: in one example the range of `lambda` fell from 0.143 to 0.004. On independent normal returns with no change of regime, both multipliers have a mean of one, and the spread of the Mahalanobis multiplier is 2 to 6 times smaller at 5 to 50 factors.

**One factor does not move.** `MahalanobisTarget()` now scores one asset, where it needed two. Over one asset it gives the multiplier of `PortfolioTarget()`, so a prior with one factor keeps its numbers. A `RegimeAdjustedExpWeightedCovariance` with `regime_target = MahalanobisTarget()` moves where a row has one asset to score: that row took no regime update before.

**A fit from the start costs more.** The bias factors of `MahalanobisTarget()` are computed once for each count of factors that a fit meets. That takes about 0.25 s at 5 factors, 0.5 s at 10, 1 s at 20 and 2.3 s at 50, for each batch fit. An online step reads the bias factors that the state holds, and pays nothing.
