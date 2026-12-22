```@meta
Description = "The four Black-Litterman priors take a rule for a view that reads several constant assets, in a new positional slot after the view confidences."
```

# [A rule for a view across several constants](@id migration-next-constant-view-rule)

The four Black-Litterman priors have a new field. It states the relative variances of the constants, such as two cash assets, in a view that reads more than one of them.

| Prior | New field | Position |
| --- | --- | --- |
| `BlackLittermanPrior`, `BayesianBlackLittermanPrior`, `FactorBlackLittermanPrior` | `constant` | after `views_conf` |
| `AugmentedBlackLittermanPrior` | `a_constant`, `f_constant` | after `f_views_conf` |

A call with keywords needs no change. A call of a positional constructor now needs the new argument. `EqualVarianceConstants()` is the default of the keyword.

```julia
# before
BlackLittermanPrior(pe, mp, views, sets, views_conf, rf, tau, x_src)

# now
BlackLittermanPrior(pe, mp, views, sets, views_conf, EqualVarianceConstants(), rf, tau, x_src)
```
