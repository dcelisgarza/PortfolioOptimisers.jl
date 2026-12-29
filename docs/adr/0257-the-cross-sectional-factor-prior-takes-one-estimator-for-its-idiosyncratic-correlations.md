---
status: accepted
---

# The Cross-Sectional Factor Prior takes one estimator for its idiosyncratic correlations

## Context

The asset covariance of a Cross-Sectional Factor Prior is `L F L' + D`, where `D` is the covariance of
the idiosyncratic returns. The variances of `D` come from `ve`. Its correlations came from three
fields: `ce` estimated them, `t` set each correlation of size `t` or less to zero, and `pdm` repaired
the result. The default, `t = 0`, meant "no correlation", so the prior ignored a `ce` that the caller
gave and forgot a threshold for. No value of the three fields kept every correlation, and no value
kept the correlations of the share classes of one issuer alone.

`BlockDiagonalCovariance` (ADR 0256) states that last rule, for any returns. It needs a place in the
prior, and a fourth field would make the rule of `D` harder to read.

## Decision

1. **The field `ce` states the whole rule, and its default is `nothing`.** `nothing` is the diagonal.
   The fields `t` and `pdm` of the prior are gone.
2. **`ThresholdedCovariance(; ce, t, pdm)` is a covariance estimator** with the rule of the two fields:
   the variances of `ce`, each correlation above `t`, and the repair `pdm`. It is of use outside the
   prior too. `t` has the default `0.0`, as the field of the prior had. It cuts nothing, so
   `ThresholdedCovariance(; ce)` only repairs the matrix of `ce`. The caller states each threshold that
   cuts, because no one value fits each sample.
3. **`ve` gives the variances, and `ce` gives the correlations alone.** The prior fits `ce` on the
   standardised idiosyncratic returns, takes the correlations, and scales them by the published
   variances. The diagonal of `D` is those variances, so no choice of `ce` moves the risk of one asset
   alone. It is exact under the default repair, and equal to rounding under `PositiveDefinite()`.
4. **The correlation reads the variances before their warm-up mask when `ve` knows its centre.**
   `warmup_variance_series` (ADR 0256) gives them. The mask states when a variance is good enough to
   publish. A return in the warm-up is still an observation of the pair. This holds for an exponentially
   weighted variance estimator with `centring = PreCentred()` in `ve`, which the default is: the variance holds the square of the last
   return with its full weight, and that bounds each standardised return. Under an estimated centre
   there is no bound. The variance after two returns is their difference alone, and two close returns
   give a standardised return of any size, which then rules the correlation. Every other `ve` therefore
   gives the published variances, and the correlation leaves the warm-up out, as before. The scenarios
   and the diagonal read the published variances under each `ve`. `standardises_in_warmup` answers it.
   Both series read the residuals under the rule `variance_l1mask` of the prior, so that rule moves the
   correlations too.
5. **The prior fits the inner estimator of the two wrappers, and then applies their rule.** The Scatter
   Completion `scomp` and the Core Bound `mincore` state the pairs that a robust estimator leaves out,
   and they act between the two steps. They stay fields of the prior, because a covariance
   estimator reads one sample, and they read the masks of the prior. The carry fold folds the inner
   estimator of a `ThresholdedCovariance` in the same place.
6. **The prior reads the Known Groups of a `BlockDiagonalCovariance` over the whole panel**, and cuts
   them to the fitted observations, so the label of an asset does not depend on the warm-up of the
   factors. The constructor refuses a `group` inside another estimator, which would get no panel.
7. **A plain covariance estimator gets no repair.** An indefinite block has no square root. The prior
   then warns and gives the `NaN` estimate, as it does for each window that it cannot fit, and a solve
   falls back. `ThresholdedCovariance(; ce)` keeps every correlation and repairs.
8. **`BlockDiagonalCovariance` has no fold in the carry.** The labels and the links of a later
   observation can change a block, so the call with no data fits the blocks over every row.
   `FoldOrRefit()` does so, and `FoldOnly()` refuses it by name.

## Measurements

A panel of 60 assets and 300 observations with late listings, delistings and missing returns. The
default prior gives the same bits, in the batch fit and in the carry fold, and it allocates no more:
23.6 MB in the batch fit before and after. For a threshold of 0.2 and of 0.5 with `min_obs = 1` in
`ve`, which has no warm-up, the largest difference of an entry of `D` is 1e-19, where the largest
entry is 1.2e-3. With the default warm-up of `ve` it is 5.3e-5, from point 4.

## Considered options

- **Keep `t` and `pdm`, and add a field for the blocks.** Two rules for one matrix need an order, and
  each new rule adds a field.
- **The prior repairs each block, also that of a plain estimator.** The prior would then need a `pdm` of
  its own beside those of the two wrappers, and a repair with no message changes correlations that the
  caller asked for. A warning is louder than a silent change.
- **`ce` gives the variances too.** The scenarios, the weights of the regression and the diagonal
  would then read two variances of one asset.
- **The variances before the mask under each `ve`.** A model of the two recursions with a correlation of
  0.9 has 120 rows and 4000 samples. The root mean square error with the warm-up rows is about 0.10 under
  `EstimatedCentring()`, and 0.024 without them. Under `PreCentred()`, with 60 rows, the warm-up rows
  lower it from about 0.05 to 0.03.
- **`t` with no default.** The name of the estimator does not say that `ThresholdedCovariance(; ce)` cuts
  nothing. The maintainer chose the default of zero (2026-12-25): it is the default that the field had,
  it has a use of its own as the repair of a plain estimator, and the docstring states it.

## Consequences

- A `ce` with no threshold had no effect before, and it now gives a full matrix.
- With a threshold, the correlations move for a sample with a warm-up. A stored result of the oracle
  reads the published variances, so the parity test compares the step on those rows (ADR 0186).
- An asset outside the core of a robust estimator is in no block under `DiagonalCompletion()`.
