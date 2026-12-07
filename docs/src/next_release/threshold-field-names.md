```@meta
Description = "Migration notes: every field that holds a threshold is named t"
```

# [Every field that holds a threshold is named `t`](@id migration-next-threshold-field-names)

`GerberCovariance`, `PairwiseCorrelation` and `ConcentrationLimitEstimator` name their threshold `t`. Four types used other names, and they now use `t` too. Each old keyword is gone, so a call that states it raises a `MethodError`. State the new name with the same value. The numbers do not move.

| Type | Old field and keyword | New field and keyword |
| --- | --- | --- |
| `CrossSectionalFactorPrior` | `th` | `t` |
| `RegressionSlope` | `threshold` | `t` |
| `GaussianWeightedDoubleEstimate` | `cutoff` | `t` |
| `MissingDataFilter` | `col_thr`, `row_thr` | `col_t`, `row_t` |

- **The keywords of the forecast rules that build these types** follow them. `LocalAdaptiveLearning(; threshold = 0.1)` is `LocalAdaptiveLearning(; t = 0.1)`, and `GaussianWeightingReversion(; cutoff = 0.005)` is `GaussianWeightingReversion(; t = 0.005)`.
- **`MissingDataFilterResult` holds `row_t`**, where it held `row_thr`.
- **The message of a threshold outside its range** names the new field, such as `0 <= t <= 1` for `CrossSectionalFactorPrior` and `0 <= col_t <= 1` for `MissingDataFilter`. So does the message of the carry rule of `CrossSectionalFactorPrior`: "`t = 0.2` estimates the idiosyncratic correlation again over every row".
- **A keyword of a function keeps its name.** `idio_tail_rate`, `idio_calibration_summary`, `factor_model_summary`, `cs_regression_t_stat_exceedance_rate`, their plots and the report keep `threshold` and `weight_threshold`. In `cs_regression_t_stat_exceedance_rate`, `t` already names the t-statistics.
