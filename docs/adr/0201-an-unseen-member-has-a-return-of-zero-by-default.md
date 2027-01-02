---
status: accepted
---

# An Unseen Member has a return of zero by default

## Context

A constrained Factor Family of a `CrossSectionalFactorPrior` carries a benchmark-weighted
zero-sum condition, and the Factor Family Basis imposes it by dropping one member. The exposures
lag the returns, so the condition of an observation reads the benchmark weights of the lagged
observation. An asset that loads on a member there can leave the regression sample of the
observation, for example when it delists.

[#1606](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1606) found such a row. On
`parity_panel(; T = 300, N = 60, seed = 1601)`, the industry Utilities holds one asset, which
delists after data row 225. At data row 226 no asset of the sample loads on Utilities, but the
condition still weights it. The member then fixes the condition by itself, the condition no longer
identifies the other members, and the reduced design is rank-deficient. The pseudo-inverse answer
depends on the dropped member: 7.6e-4 on Utilities between the automatic member and Energy, and
2.5e-5 on the market and the other industries. Every other row agreed to 6.7e-17.

The oracle gives the same answers on that panel, to 2.3e-16 on every row, under both members. Its
batch solve fails on the singular row, and it takes the pseudo-inverse of every row. So the
oracle's answer at such a row depends on the dropped member too.

The data state nothing about the return of the member at such a row, so any value is a choice. A
value of zero matches two cases that the prior already answers. An Empty Factor has a return of
zero. At the rows after 226, the lagged observation gives Utilities no benchmark weight, so its
column of the reduced design is zero, and the fit already gives it a return of zero there. A
minimum-norm answer on the raw axis would not depend on the dropped member either. But it depends
on the scale of the factors, and it gives the member a return that no data state.

## Decision

**`CrossSectionalFactorPrior` takes a field `unseen`, the Unseen Member rule.** Its family is the
`public` abstract type `AbstractUnseenMemberRule`, with two exported members:

| Member | The return of an Unseen Member, and the zero-sum condition of its observation |
| --- | --- |
| `ZeroUnseenMember()`, the default | Zero. The condition holds over the members that the sample sees. |
| `SolvedUnseenMember()` | The member stays in the condition, and the solve algorithm of `cre` gives its return. This is the fit before this ADR, and the oracle's. |

An Unseen Member is a member that no asset of positive regression weight loads on at one
observation. `GLOSSARY.md` states the term.

**The verb.** Each member implements `unseen_member_design(rule, fcb, B, Zl, W)`, which the
`# Interfaces` section of `AbstractUnseenMemberRule` states. The pairs of positive weight in `W` are
the sample of each observation. It returns the design `Z` that the regression solves and one matrix
`P_t` per changed observation, and the fit stores `P_t h_t`, where `h_t` are the coefficients of
`t`. Under `ZeroUnseenMember`, `P_t` is the identity with a zero
column at each retained Unseen Member. When the dropped member is unseen, the condition moves onto
the retained member that the sample sees with the largest ratio. The design times the coefficients
equals the reduced exposures times the factor returns, so the residuals are those of the stored
factor returns. `P_t` is idempotent, so the changed design times the stored factor returns gives
the same fitted values.

**One rule for the batch fit and the carry fold.** The batch fit, the refit of the carry fold and
its step call the verb on the same rows, so the carry fold equals the batch fit under each member.

**The consumers read the design that the fit regressed on
([#1609](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1609)).** The
`CrossSectionalFactorModel` block stores the rule in a field `unseen`. A block that a caller builds
without a rule takes `SolvedUnseenMember()`, which changes no design. The regression diagnostics and
the standard errors of `factor_attribution` call the verb on the stored exposures, the basis and
the regression weights `rw`, so they rebuild `Z` and `P_t` from the block alone:

- The VIF and the condition number read `Z`. An Unseen Member has a zero column there, and so has
  the member that carries the condition when the dropped member is unseen, so their VIF is `NaN`.
- The t-statistics read the diagonal of `P_t G_t^+ P_t'`, where `G_t` is the Gram matrix of `Z`,
  because the stored factor returns are `P_t h_t`. An Unseen Member has a standard error of zero,
  so its t-statistic is `NaN`.
- The sandwich of the attribution is taken on `Z` and mapped to `P_t V_t P_t'`. An Unseen Member has
  a zero row and a zero column.

The bare-array method of `factor_attribution` takes the rule as the keyword `unseen`, with the
default `SolvedUnseenMember()`. The rule types are in `01_CrossSectionalRegression.jl`, which loads
before the block.

## Consequences

- Under the default, the factor returns of every row do not depend on the dropped member. On the
  panel of #1606 they agree to 6.7e-17 on every row, row 226 included. Row 226 is the only row
  that changes, and the residuals of its sample move by 3.5e-17 at most.
- The residual of an asset outside the sample reads the return of each Unseen Member that it loads
  on, so it reads zero. Before, it read a value that depended on the dropped member.
- Every stored case of the oracle states `SolvedUnseenMember()`, through `grid_config` of
  `test/parity_grid.jl`, and gives the outputs from before this ADR. `test_12x` checks that the
  default differs from the solved rule only at the rows where the solved rule depends on the
  dropped member.
- On the small grid panel, whose only Utilities asset delists, the default moves the factor
  returns of one row by up to 4.6% of the largest factor return, and through them the factor
  moments and the asset moments.
- The carry method `fold_prior_step` dispatches on the type parameter of `cache` by its place, so
  the new field moved that place from 28 to 29.
- Complexity: the inner constructor takes one argument per field, so its `arg` rises from 28 to
  29, and `unseen_member_design` takes five arguments, so the `arg` of its file rises from 3 to 5.
  The baseline records both. The inner constructor builds its type parameters from one tuple of
  the fields, so the new field adds no line to it.
- Complexity of #1609: the field `unseen` of the block raises the `arg` of its file from 22 to 23,
  the keyword `P` of `cs_regression_t_stats` raises the `arg` of the diagnostics from 5 to 6, and
  the keyword `unseen` of the bare-array attribution raises the `arg` of its file from 11 to 12.
  The baseline records the three. The inner constructor of the block builds its type parameters
  from one tuple of the fields, as the prior does, so the block file keeps its size.
- On the panel of #1606, the diagnostics and the standard errors of row 226 read the design that
  the fit regressed on, and they do not depend on the dropped member. Before #1609 the old design
  gave `NaN` t-statistics and an `Inf` VIF to the market, Banks and Utilities at that row, and its
  sandwich took the pseudo-inverse of the rank-deficient Gram matrix.
- Under `SolvedUnseenMember()`, the fold of a move of the dropped member
  ([#1605](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1605)) still solves each
  row with an Unseen Member again
  ([#1613](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1613)). Under the default
  it solves no row with an Unseen Member again. Under both rules it solves each row with a
  dependent factor set again
  ([#1616](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/1616)).

## Amendment (2026-12-30): the split of the Return Forecast follows the rule (#3193)

The split of a Return Forecast is a regression on the latest exposures, on the reduced axis. It gave
no weight to an asset with no forecast, or with no return on the last row. When every asset of a
member had no weight, the design was deficient, and the spanned coefficients depended on the dropped
member. The split now calls `unseen_member_design` with its own weights and the basis of its row,
and maps the answer back with `unseen_member_returns`. Each row of the Return Forecast history does
the same. The calibration of `TargetReturnForecast` splits on the raw axis and keeps the orthogonal
part alone, which does not depend on the basis, so it takes no rule.

## Amendment (2026-12-30): a dropped factor has data, so its zero is an observation (#3192)

The Unfitted Return Mask gives the factor prior a gap where the regression states a return with no
data. That rule had no record of its own: #2439 decided it, and its issue and its commit hold it.
It named three cases: a factor that no asset of positive weight loads on, an Unseen Member, and a
column that `DependentColumnDrop` dropped. The third case goes.

A column that the fit drops as a combination of the others has data. Its zero and the returns of the
other factors are one solution of the fit, and the exposures times those returns are the fitted
returns. With constant exposures, `B * cov(f) * B'` over the stated values equals the covariance of
the fitted returns, whichever column goes. A gap broke that: the covariance of the assets then
depended on the dropped factor, and a factor that the fit dropped at every observation had no moment.

So `dc` keeps every dropped column, for the t-statistics and the standard errors, and `uf` marks a
factor with no data alone. The mark reads the exact zeros of the design of the Unseen Member rule,
and takes no threshold. A dropped column that no asset of positive weight loads on is still in both.

The identity stops being exact in two cases. The regime statistic of `PortfolioTarget` reads
each factor on its own, so the multiplier of a regime-adjusted covariance depends on the basis of the
factor returns, and the drop takes another basis than the default solve. The multiplier moves from 0.894 to 0.754 on the panel of #2439, where the
default solve has 0.753, and from 1.115 to 0.951 with a market, every industry and a size, where the
default solve has 1.104. With constant exposures the covariance stays proportional to the one of the
default solve. A factor whose dependence on the others moves with time, such as a beta that shrinks
to its industry, leaves a difference of 1 to 3 % in the covariance and of 6 to 10 % in the mean.

The rejected alternative keeps the zero in the mean and the covariance, and leaves the dropped
observations out of the regime statistic, with `emsk = .!dropped`. It was measured with
`RegimeAdjustedExpWeightedCovariance(; centring = PreCentred())`, a market and three industries, 300
observations and 20 seeds. The value is the mean asset volatility against the one of the factor
returns of least norm:

| Setting | Zero, mean | Zero with the mask, mean |
| --- | --- | --- |
| equal industries, constant weights | -2.3 % | -2.3 % |
| equal industries, one times 4 at row 150 | -3.7 % | +1.6 % |
| industries of 30, 20 and 10 assets | +1.0 % | +1.0 % |
| the same, the second times 4 at row 150 | +1.0 % | +1.0 % |
| equal industries, weights that drift | -2.9 % | +6.6 % |

The worst run of a setting is -22 to -31 % with the zero, and -21 to +44 % with the mask. A gap gives
`NaN` in 88 of the 100 runs. Where the fit drops one industry at every observation, the zero and the
mask agree, and the worst run is still -22 %. So the runs of zeros are not the only cause: the basis
of the factor returns is, and a mask of the dropped observations does not cure it.

`regime_target = MahalanobisTarget()` reads the factor covariance as a whole. When the fit drops the
same factor at every observation, it gives one multiplier for each choice of the dropped factor, and
for each dropped member of a Factor Family. A simulated market with three industries gives the same
multiplier to 12 digits. `PortfolioTarget` gives 0.87 and 1.26 for two dropped factors on one seed,
and 0.959 and 1.278 for two dropped members of the family. When the dropped factor changes with time,
`MahalanobisTarget` differs by up to about 7 %. The docstring of `DependentColumnDrop` names this
target. No new type states how a redundant factor is read.

The maintainer ruled this on 2026-12-30.

## Amendment (2027-01-01): the factor prior reads every member of a family, and the moments go onto the latest condition (#3260)

The factor prior `pe` of a Cross-Sectional Factor Prior read the reduced axis, which has no column for the dropped member. A holiday of a kept member gave a gap to that member, and a holiday of the dropped member gave none. So the prior depended on the dropped member. It depended on it with no gap too, when the benchmark weights move: each observation holds its own condition, and the reduction wrote all of them on the latest one along the axis of the dropped member.

**The rule.**

1. `pe` reads the raw factor axis, with a column for every member. An Unseen Member is a gap alone, and `csr.uf` marks it on that axis.
2. Each observation goes onto the zero-sum condition of the latest one before `pe` reads it. The condition of a row holds its seen members alone.
3. The moments of `pe` go onto the same condition, and then onto the axes that the rest of the fit reads. `f_mp` reads a basis of full rank that drops the member with the largest weight, for every choice of the dropped member.
4. A member that `pe` states no moment for leaves the condition of the moments. Only the assets that load on it lose their moments.

**The projection is oblique.** With `c` the condition and `n` the direction of the factor returns that moves no asset return (`B n = 0`), the change is `f - n (c'f) / (c'n)`. For a one-hot family beside a market, `n` is one on the market and minus one on each member. So `B f` stays for each asset, and the weighted mean of the family goes from the members to the market. The orthogonal projection moves `f` along `c`. It is equal to the oblique one at equal weights only, and it changes the returns of the assets elsewhere.

**Why step 2.** The default factor covariance calibrates on the squared Mahalanobis distance, whose mean is the number of directions of the returns. The raw axis has one direction less than columns. When the ratios move, or after one gap, the eigenvalue of that direction is small and not zero, so the target counted it, and the multiplier of the covariance fell by the inverse of the number of factors. On one condition the direction has a variance of zero. The regime step now also reads the rank of the returns after a gap, from a second moment with a zero at each gap, because the pairs of the covariance read different rows there. During a suspension the members that are present hold the condition between them, and the same moment shows it.

**The fold.** The latest condition moves at each step. So with a constrained family the carry fold keeps the factor returns, folds nothing into `pe`, and folds `pe` over them at each call with no data. The fold is then equal to the batch fit for each choice, also after a Batch Choice moves. The state keeps the bias factors of the regime step in a Fit Memory, which `with_fit_memory` puts into each estimator of the tree of `pe` that computes such constants. They depend on the parameters of the estimator and not on the returns, so only the first answer of a stream computes them, and every answer stays equal to the batch fit to the bit. One answer at 5, 20 and 50 factors over 1000 kept rows goes from 178, 876 and 1887 ms to 19, 81 and 364 ms. One fixed condition, such as equal weights, would keep a fold of `pe` at a constant cost and gives the same moments for a linear `pe`. A view in `pe` would then read the returns over the equal-weighted mean of the family, which is not the return that the prior reports.

`carry = FoldOnly()` refuses a constrained family in the constructor, because the cost of an answer grows with the stream. The error names the families and points to `FoldOrRefit()`. This replaces the earlier rule, which refused only a Batch Choice with an automatic member.

**A horizon.** The condition holds for the returns of one period. So with a horizon the projection acts on the one-period image of the moments of `pe`, and on a one-period covariance that a posterior states, and compounds the answer back. `ScaledHorizonLift` reads the moments over the horizon, where the compounded returns of the members do not hold the condition. It reads the compounded moments of each raw factor, and puts them onto the condition. With a market, this second projection moves no asset moment, so `B` on the reduced moments is the raw `B` on the raw moments over the horizon. With no factor that is the sum of the members, the weighted mean of the compounded members leaves the model. For industries alone, the covariance is then 1.4 % away from the one of the raw moments at a horizon of 21, and 18 % at 252. Before, the choice of the dropped member moved the covariance by 2.6 % at 21 and by 35 % at 252, with a market, no gap and constant weights.

**Measured.** The default `pe`, a market and `K` members, 400 observations, benchmark weights that move. The value is the error of the covariance of the assets as a share of its norm, in the mean over the seeds. In the last two rows a member has no return over the last 120 observations, and the value in brackets is the volatility of its assets as a share of the true one.

| Case | `main` | This rule | Whole family a gap | Stated zero | Axis that the data choose |
| --- | --- | --- | --- | --- | --- |
| K = 3, no gap | 0.168 | 0.169 | 0.181 | 0.181 | 0.169 |
| K = 3, one holiday | 0.168 | 0.169 | 0.182 | 0.181 | 0.169 |
| K = 3, each member closed on 4 % of the rows | 0.166 | 0.172 | 0.209 | 0.177 | 0.166 |
| K = 3, the largest member suspended | 0.317 (0.835) | 0.200 (1.007) | 0.238 | 0.370 | 0.182 |
| K = 3, the smallest member suspended | 0.185 | 0.177 | 0.245 | 0.259 | 0.186 |
| K = 11, no gap | 0.165 | 0.165 | | | |
| K = 11, each member closed on 4 % of the rows | 0.166 | 0.165 | | | |
| K = 11, the largest member suspended | 0.184 (0.875) | 0.167 (0.994) | | | |
| K = 20, each member closed on 4 % of the rows | 0.141 | 0.142 | | | |
| K = 20, the largest member suspended | 0.167 (0.886) | 0.148 (0.986) | | | |
| K = 40, one holiday | 0.150 | 0.150 | | | |
| K = 40, each member closed on 4 % of the rows | 0.191 | 0.148 | | | |

`main` is the automatic dropped member. Another choice of the member moves the covariance of `main` by 6 % to 170 %, and the covariance of this rule by less than 3e-14. The seeds are 20, 10, 8 and 4 for the four values of K, so a difference of 0.006 is noise. With a `pe` that denoises, the error with no gap falls from 0.235, 0.199 and 0.198 to 0.226, 0.141 and 0.125 at 11, 20 and 40 members, because the rule gives the denoiser the same basis for each choice.

**The rejected alternatives.**

- *The whole family is a gap* at a row where its condition weighs an Unseen Member. It gives one mask for each choice, and the family loses the returns of the members that traded. With exponential weights and a holiday of each member on 4 % of the rows, the error is 0.136, 0.166 and 0.191 for 3, 11 and 20 members, against 0.133, 0.149 and 0.152 for the mask of the member alone with the largest member dropped. It is the best rule in no case above.
- *The factor prior reads the axis of one member that the data choose.* It gives one answer with the same error as the rule. A view or a value of `pe` by place then names another member when the data move, and the chosen member has no name in `pe`.
- *The moments alone are projected*, with no step 2. It is right for a linear `pe`. Under the default the error with 3 members goes from 0.14 to 0.29 at 4 % of holidays.
- *The Unseen Member has an observation of zero.* It stays as `UnmaskedUnfittedReturn()`, for a comparison with the source of the model. A suspension then pulls the variance of the member down.
