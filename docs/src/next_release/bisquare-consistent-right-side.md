```@meta
Description = "Migration notes: the bisquare rho takes the right side bdp (1 - p/n) by default, and AsymptoticRightSide gives the old results"
```

# [The bisquare rho takes the right side of a finite sample](@id migration-next-bisquare-consistent-right-side)

`BisquareRho` gains the field `rhs`, the rule for the right side `b` of the equation of the M-scale. The constant `c²` of the rho comes from the same `b`. The default `FiniteSampleRightSide()` takes `b = bdp (1 - p/n)`, the right side that `RockeRho` already takes. The old rule `b = bdp` is `AsymptoticRightSide()`.

Under the old rule, the S estimate at `bdp = 1/2` need not exist on a window of `n <= 2p` observations of `p` assets. The search then returned a local solution, and more starts of `FastS` gave a smaller determinant. Under the new default, the estimate exists on every window of `n > p` observations, and more starts of the search do not take its determinant towards zero.

| Before | Now |
| --- | --- |
| `BisquareRho()` takes `b = bdp`, and `c²` at `bdp` | It takes `b = bdp (1 - p/n)`, and `c²` at that `b`. `BisquareRho(; rhs = AsymptoticRightSide())` takes `b = bdp` |
| `BisquareRho` has no field, and prints as `BisquareRho()` | It has the field `rhs`, and prints the rule |
| `s_tuning(BisquareRho(), bdp, n, p)` does not read `n` | It reads `n` through `s_right_side(rho.rhs, bdp, n, p)` |
| The default S and MM estimates match the default call of `CovSest` and `CovMMest` of the R package `rrcov` | They match `CovSest(bdp = (n - p)/(2n))` and `CovMMest(bdp = (n - p)/(2n))` |

## Results that move

Each result of a default `SCovariance` or `MMCovariance` moves, and so does each result of an estimator, a prior or an optimisation that reads one of them. A `RockeRho` and an `MCDCovariance` with `BisquareReweighting` do not move. The estimate moves towards the sample covariance, more so on a short window, because a small `b` gives a large `c²`.

| Sample | S estimate | MM estimate |
| --- | --- | --- |
| 100 observations of 3 assets, 5 outliers | 3.7 % | 0.7 % |
| 1000 observations of 3 assets | 0.03 % | below 0.01 % |
| 500 observations of 10 assets | 0.1 % | 0.01 % |
| 50 observations of 10 assets | 5.3 % | 0.2 % |
| 30 observations of 10 assets | 16 % | 0.7 % |
| 13 to 20 observations of 10 assets | 27 % to 39 % | 26 % to 30 % |
| 25 observations of 5 assets | 16 % | 2.1 % |
| 15 observations of 5 assets | 30 % | 6 % |
| 7 to 10 observations of 5 assets | 44 % to 50 % | 27 % to 48 % |

Each value is the median of `norm(new - old) / norm(old)` of the covariance over 5 normal samples with a random covariance, except the first row, which is one sample. The value changes much from sample to sample on a short window. At 15 observations of 5 assets, the 5 samples give 3.5 % to 42 %.

## Get the old results back

Name the old rule in the rho of the S estimate:

```julia
ce = SCovariance(; rho = BisquareRho(; rhs = AsymptoticRightSide()))
ce = MMCovariance(; s = SCovariance(; rho = BisquareRho(; rhs = AsymptoticRightSide())))
```

This rule gives the old results bit for bit.
